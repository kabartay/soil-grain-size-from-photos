"""Reads the unzipped competition download (``data/raw``; ``SOILGSD_DATA`` moves it).

Expected layout (docs/DATA.md)::

    data/raw/Training_labels_updated.csv
    data/raw/sample_submission.csv
    data/raw/ppm_updated.csv
    data/raw/Training-All_Photos_updated/**.jpg
    data/raw/Test_All_Photos/**.JPG
"""

from __future__ import annotations

import csv
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from soilgsd.application.ports import Dataset, FloatArray
from soilgsd.domain.errors import DataError
from soilgsd.domain.grid import COLUMNS
from soilgsd.domain.samples import Camera, Photo, match_camera, match_sample

DATA_ROOT = Path(os.environ.get("SOILGSD_DATA", "data/raw"))
"""Default location of the competition files."""

LABELS = "Training_labels_updated.csv"
CAMERAS = "ppm_updated.csv"
SAMPLE_SUBMISSION = "sample_submission.csv"
TRAIN_PHOTOS = "Training-All_Photos_updated"
TEST_PHOTOS = "Test_All_Photos"
PHOTO_SUFFIXES = frozenset({".jpg", ".jpeg"})


def _read_rows(path: Path, required: Sequence[str]) -> list[dict[str, str]]:
    """CSV rows as dicts, checking the file exists and has the ``required`` columns.

    Raises:
        DataError: missing file, unreadable file, or missing columns.
    """
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            header = reader.fieldnames or []
    except OSError as exc:
        raise DataError(f"cannot read {path}: {exc}") from exc
    missing = [c for c in required if c not in header]
    if missing:
        raise DataError(f"{path.name} lacks columns {missing}")
    return rows


def read_cameras(path: Path) -> list[Camera]:
    """Camera table from ``ppm_updated.csv`` (columns phone, width, height, ppm).

    Raises:
        DataError: unreadable file or a non-numeric value.
    """
    try:
        return [
            Camera(r["phone"].strip(), int(r["width"]), int(r["height"]), float(r["ppm"]))
            for r in _read_rows(path, ("phone", "width", "height", "ppm"))
        ]
    except ValueError as exc:
        raise DataError(f"{path.name}: {exc}") from exc


def read_curves(path: Path) -> tuple[tuple[str, ...], FloatArray]:
    """Sample ids and (n, 11) curves from a labels or submission CSV with the standard header.

    Raises:
        DataError: unreadable file, missing columns or a non-numeric value.
    """
    rows = _read_rows(path, ("sample_id", *COLUMNS))
    try:
        curves = np.asarray([[float(r[c]) for c in COLUMNS] for r in rows], dtype=np.float64)
    except ValueError as exc:
        raise DataError(f"{path.name}: {exc}") from exc
    return tuple(r["sample_id"] for r in rows), curves.reshape(len(rows), len(COLUMNS))


@dataclass(frozen=True)
class KaggleFiles:
    """:class:`~soilgsd.application.ports.DatasetSource` over the unzipped competition download."""

    root: Path = DATA_ROOT

    def load(self) -> Dataset:
        """Labels, test ids and every photo, each matched to its camera and sample.

        Raises:
            DataError: a file or folder is missing, a photo matches no camera or sample, or a sample has no photo.
        """
        cameras = read_cameras(self.root / CAMERAS)
        train_ids, curves = read_curves(self.root / LABELS)
        test_ids, _ = read_curves(self.root / SAMPLE_SUBMISSION)
        photos = [
            *self._photos(self.root / TRAIN_PHOTOS, cameras, train_ids),
            *self._photos(self.root / TEST_PHOTOS, cameras, test_ids),
        ]
        covered = {p.sample_id for p in photos}
        missing = [s for s in (*train_ids, *test_ids) if s not in covered]
        if missing:
            raise DataError(f"samples without photos: {missing}")
        return Dataset(train_ids, curves, test_ids, tuple(photos))

    @staticmethod
    def _photos(folder: Path, cameras: Sequence[Camera], sample_ids: Sequence[str]) -> list[Photo]:
        """Every photo under ``folder`` (recursively), matched to a camera and one of ``sample_ids``."""
        if not folder.is_dir():
            raise DataError(f"photo folder not found: {folder}")
        photos = []
        for path in sorted(folder.rglob("*")):
            if path.suffix.lower() in PHOTO_SUFFIXES and not path.name.startswith("."):
                camera = match_camera(path.name, cameras)
                photos.append(Photo(str(path), camera, match_sample(path.name, camera, sample_ids)))
        return photos

"""Reads the competition files from ``data/raw`` (``SOILGSD_DATA`` overrides the location)."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np

from soilgsd.application.ports import Dataset
from soilgsd.domain.grid import COLUMNS
from soilgsd.domain.samples import Camera, Photo, match_camera, match_sample

DATA_ROOT = Path(os.environ.get("SOILGSD_DATA", "data/raw"))
LABELS = "Training_labels_updated.csv"
CAMERAS = "ppm_updated.csv"
SAMPLE_SUBMISSION = "sample_submission.csv"
PHOTO_SUFFIXES = {".jpg", ".jpeg"}


def read_cameras(path: Path) -> list[Camera]:
    """Camera table from ``ppm_updated.csv`` (columns phone, camera, width, height, ppm)."""
    with path.open(newline="") as handle:
        return [
            Camera(row["phone"], int(row["width"]), int(row["height"]), float(row["ppm"]))
            for row in csv.DictReader(handle)
        ]


def read_curves(path: Path) -> tuple[tuple[str, ...], np.ndarray]:
    """Sample ids and (n, 11) curves from a labels or submission CSV with the standard header."""
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    ids = tuple(r["sample_id"] for r in rows)
    curves = np.asarray([[float(r[c]) for c in COLUMNS] for r in rows], dtype=float)
    return ids, curves


class KaggleFiles:
    """:class:`~soilgsd.application.ports.DatasetSource` over the unzipped competition download."""

    def __init__(self, root: Path = DATA_ROOT) -> None:
        self.root = Path(root)

    def load(self) -> Dataset:
        """Labels, test ids and every photo, each matched to its camera and sample."""
        cameras = read_cameras(self.root / CAMERAS)
        train_ids, curves = read_curves(self.root / LABELS)
        test_ids, _ = read_curves(self.root / SAMPLE_SUBMISSION)
        photos = []
        for path in sorted(self.root.rglob("*")):
            if path.suffix.lower() not in PHOTO_SUFFIXES:
                continue
            ids = train_ids if "Training" in str(path) else test_ids
            camera = match_camera(path.name, cameras)
            photos.append(Photo(str(path), camera, match_sample(path.name, camera, list(ids))))
        missing = [s for s in train_ids + test_ids if not any(p.sample_id == s for p in photos)]
        if missing:
            raise ValueError(f"samples without photos: {missing}")
        return Dataset(train_ids, curves, test_ids, tuple(photos))

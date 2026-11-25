"""Per-photo feature cache: one ``.npz`` per extractor under ``<cache>/features``, filled in parallel.

Each file holds two arrays, ``paths`` (photo paths) and ``values`` (one row per path), so a cache can grow as new
photos appear. Files are written atomically; a corrupt or inconsistent file is discarded and rebuilt.
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from soilgsd.adapters.images import CACHE_ROOT, atomic_write_bytes
from soilgsd.application.ports import FeatureExtractor, FloatArray, PhotoFeatures
from soilgsd.domain.errors import ConfigurationError, DataError
from soilgsd.domain.samples import Photo

FORMAT_VERSION = 2
"""Bumped when the file layout changes; part of the file name."""


def _extract(job: tuple[FeatureExtractor, Photo]) -> FloatArray:
    """Worker entry point (module level so it pickles)."""
    extractor, photo = job
    return np.asarray(extractor.extract(photo), dtype=np.float64)


@dataclass(frozen=True)
class FeatureCache:
    """Computes per-photo features with an extractor, reusing what is already on disk.

    Attributes:
        extractor: the feature extractor; its ``name`` is the cache key.
        workers: worker processes for missing photos (1 runs in-process). Keep at 4 or below on the shared Mac.
            An extractor with a ``max_workers`` attribute caps it (GPU models use 1).
        cache_root: cache root; ``None`` uses :data:`CACHE_ROOT` at call time.
    """

    extractor: FeatureExtractor
    workers: int = 4
    cache_root: Path | None = None

    def __post_init__(self) -> None:
        if self.workers < 1:
            raise ConfigurationError(f"workers must be >= 1, got {self.workers}")

    @property
    def path(self) -> Path:
        """The cache file of this extractor."""
        root = CACHE_ROOT if self.cache_root is None else self.cache_root
        return root / "features" / f"{self.extractor.name}.v{FORMAT_VERSION}.npz"

    def _read(self) -> dict[str, FloatArray]:
        """Cached rows by photo path; empty when there is no usable file."""
        if not self.path.exists():
            return {}
        try:
            with np.load(self.path, allow_pickle=False) as data:
                paths, values = data["paths"], data["values"]
            if values.ndim != 2 or len(paths) != len(values):
                raise ValueError("inconsistent arrays")
            return {str(p): v for p, v in zip(paths, values, strict=True)}
        except (OSError, KeyError, ValueError):
            self.path.unlink(missing_ok=True)
            return {}

    def _write(self, rows: dict[str, FloatArray]) -> None:
        paths = sorted(rows)
        buffer = io.BytesIO()
        np.savez(buffer, paths=np.array(paths), values=np.stack([rows[p] for p in paths]))
        atomic_write_bytes(self.path, buffer.getvalue())

    def features(self, photos: Sequence[Photo]) -> PhotoFeatures:
        """Features of ``photos`` (row-aligned), computing only the rows missing from the cache.

        Raises:
            DataError: an extractor returned vectors of different lengths or non-finite values.
        """
        rows = self._read()
        todo = [p for p in photos if p.path not in rows]
        if todo:
            jobs = [(self.extractor, p) for p in todo]
            workers = min(self.workers, int(getattr(self.extractor, "max_workers", self.workers)))
            if workers > 1 and len(todo) > 1:
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    values = list(pool.map(_extract, jobs))
            else:
                values = [_extract(job) for job in jobs]
            rows.update({p.path: v for p, v in zip(todo, values, strict=True)})
            widths = {v.shape for v in rows.values()}
            if len(widths) != 1:
                raise DataError(f"{self.extractor.name}: feature vectors of different shapes {sorted(widths)}")
            self._write(rows)
        return PhotoFeatures(tuple(photos), np.stack([rows[p.path] for p in photos]))

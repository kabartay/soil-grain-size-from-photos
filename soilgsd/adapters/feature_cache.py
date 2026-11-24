"""Per-photo feature cache: one ``.npz`` per extractor under ``data/cache/features``, filled in parallel."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from soilgsd.adapters.images import CACHE_ROOT
from soilgsd.application.ports import FeatureExtractor, PhotoFeatures
from soilgsd.domain.samples import Photo


def _run(args: tuple[FeatureExtractor, Photo]) -> np.ndarray:
    extractor, photo = args
    return extractor.extract(photo)


def photo_features(
    extractor: FeatureExtractor, photos: Sequence[Photo], workers: int = 4, cache: Path | None = None
) -> PhotoFeatures:
    """Features of ``photos`` (row-aligned), computing only those missing from the cache.

    ``workers`` stays at 4 or below by default: the machine is shared (CLAUDE.md).
    """
    path = (CACHE_ROOT if cache is None else cache) / "features" / f"{extractor.name}.npz"
    stored: dict[str, np.ndarray] = {}
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            stored = {k: data[k] for k in data.files}
    todo = [p for p in photos if p.path not in stored]
    if todo:
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                values = list(pool.map(_run, [(extractor, p) for p in todo]))
        else:
            values = [extractor.extract(p) for p in todo]
        stored.update({p.path: v for p, v in zip(todo, values, strict=True)})
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **stored)
    return PhotoFeatures(tuple(photos), np.stack([stored[p.path] for p in photos]))

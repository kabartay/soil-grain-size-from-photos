"""Ports: the interfaces adapters implement. The application layer depends only on these."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from soilgsd.domain.samples import Photo


@dataclass(frozen=True)
class Dataset:
    """Everything a run needs: training samples with labels, test samples, and every photo.

    Attributes:
        train_ids: training sample ids, in label order.
        train_curves: (n_train, 11) percent passing.
        test_ids: test sample ids, in ``sample_submission.csv`` order.
        photos: every photo, training and test.
    """

    train_ids: tuple[str, ...]
    train_curves: np.ndarray
    test_ids: tuple[str, ...]
    photos: tuple[Photo, ...]

    def photos_of(self, sample_id: str) -> list[Photo]:
        """The photos of one sample, in path order."""
        return sorted((p for p in self.photos if p.sample_id == sample_id), key=lambda p: p.path)

    def curve_of(self, sample_id: str) -> np.ndarray:
        """The label of one training sample."""
        return self.train_curves[self.train_ids.index(sample_id)]


class DatasetSource(Protocol):
    """Loads the competition files."""

    def load(self) -> Dataset:
        """Read labels, test ids, cameras and photos."""
        ...


class FeatureExtractor(Protocol):
    """Turns one photo into a fixed-length feature vector."""

    @property
    def name(self) -> str:
        """Stable identifier including every parameter; used as the cache key."""
        ...

    def extract(self, photo: Photo) -> np.ndarray:
        """Feature vector of one photo (1-D float array)."""
        ...


class CurveModel(Protocol):
    """Regresses grading curves on features. Outputs may be invalid; the caller repairs them."""

    @property
    def name(self) -> str:
        """Human-readable description including hyper-parameters."""
        ...

    def fit(self, features: np.ndarray, curves: np.ndarray) -> CurveModel:
        """Fit on (n, d) features and (n, 11) curves; returns self."""
        ...

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Raw (n, 11) curve predictions."""
        ...


class ModelFactory(Protocol):
    """Builds a fresh, unfitted model per fold."""

    def __call__(self) -> CurveModel: ...


@dataclass(frozen=True)
class PhotoFeatures:
    """Per-photo features, row-aligned with ``photos``."""

    photos: Sequence[Photo]
    values: np.ndarray

    def rows(self, sample_ids: Sequence[str], cameras: Sequence[str] | None = None) -> np.ndarray:
        """Indices of the photos of ``sample_ids`` (optionally only those taken by ``cameras``)."""
        wanted = set(sample_ids)
        allowed = None if cameras is None else set(cameras)
        return np.array(
            [i for i, p in enumerate(self.photos)
             if p.sample_id in wanted and (allowed is None or p.camera.name in allowed)],
            dtype=int,
        )  # fmt: skip

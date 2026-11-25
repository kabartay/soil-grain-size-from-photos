"""Ports and data containers of the application layer.

Adapters implement the protocols (:class:`DatasetSource`, :class:`FeatureExtractor`, :class:`CurveModel`); use
cases depend only on these and on the validated containers :class:`Dataset` and :class:`PhotoFeatures`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from soilgsd.domain.errors import DataError
from soilgsd.domain.grid import N_POINTS
from soilgsd.domain.samples import Photo

FloatArray = NDArray[np.float64]
"""Float64 array alias used throughout the package."""

GroupArray = NDArray[np.int_]
"""One site label per training row."""


@dataclass(frozen=True)
class Dataset:
    """Everything a run needs: training samples with labels, test samples, and every photo.

    Attributes:
        train_ids: training sample ids, in label order.
        train_curves: (n_train, 11) percent passing, row-aligned with ``train_ids``.
        test_ids: test sample ids, in ``sample_submission.csv`` order.
        photos: every photo, training and test.

    Raises:
        DataError: duplicate ids, labels of the wrong shape, or a photo of an unknown sample.
    """

    train_ids: tuple[str, ...]
    train_curves: FloatArray
    test_ids: tuple[str, ...]
    photos: tuple[Photo, ...]

    def __post_init__(self) -> None:
        ids = self.train_ids + self.test_ids
        if len(set(ids)) != len(ids):
            raise DataError("sample ids are not unique across training and test")
        if self.train_curves.shape != (len(self.train_ids), N_POINTS):
            raise DataError(f"labels have shape {self.train_curves.shape}, expected ({len(self.train_ids)}, 11)")
        unknown = {p.sample_id for p in self.photos} - set(ids)
        if unknown:
            raise DataError(f"photos of unknown samples: {sorted(unknown)}")

    def photos_of(self, sample_id: str) -> list[Photo]:
        """The photos of one sample, in path order."""
        return sorted((p for p in self.photos if p.sample_id == sample_id), key=lambda p: p.path)

    def curve_of(self, sample_id: str) -> FloatArray:
        """The label of one training sample.

        Raises:
            DataError: ``sample_id`` is not a training sample.
        """
        try:
            row = self.train_ids.index(sample_id)
        except ValueError:
            raise DataError(f"{sample_id!r} is not a training sample") from None
        curve: FloatArray = self.train_curves[row]
        return curve

    def curves_of(self, sample_ids: Sequence[str]) -> FloatArray:
        """Labels of several training samples, row-aligned with ``sample_ids``."""
        return np.asarray([self.curve_of(s) for s in sample_ids], dtype=np.float64).reshape(-1, N_POINTS)


@dataclass(frozen=True)
class PhotoFeatures:
    """Per-photo feature vectors, row-aligned with ``photos``.

    Raises:
        DataError: the matrix is not 2-D, its row count differs from the photo count, or it has non-finite values.
    """

    photos: tuple[Photo, ...]
    values: FloatArray

    def __post_init__(self) -> None:
        if self.values.ndim != 2 or self.values.shape[0] != len(self.photos):
            raise DataError(f"feature matrix {self.values.shape} does not match {len(self.photos)} photos")
        if not np.all(np.isfinite(self.values)):
            bad = sorted({self.photos[i].path for i in np.where(~np.isfinite(self.values))[0]})
            raise DataError(f"non-finite features for {len(bad)} photos, e.g. {bad[0]}")

    @property
    def width(self) -> int:
        """Number of features per photo."""
        return int(self.values.shape[1])

    def rows(self, sample_ids: Sequence[str], cameras: Sequence[str] | None = None) -> NDArray[np.intp]:
        """Indices of the photos of ``sample_ids``, optionally only those taken by the named ``cameras``."""
        wanted = set(sample_ids)
        allowed = None if cameras is None else set(cameras)
        return np.array(
            [i for i, p in enumerate(self.photos)
             if p.sample_id in wanted and (allowed is None or p.camera.name in allowed)],
            dtype=np.intp,
        )  # fmt: skip

    def hstack(self, other: PhotoFeatures) -> PhotoFeatures:
        """Column-wise concatenation with features of the same photos.

        Raises:
            DataError: the two tables cover different photos or a different order.
        """
        if self.photos != other.photos:
            raise DataError("cannot concatenate features of different photo lists")
        return PhotoFeatures(self.photos, np.hstack([self.values, other.values]))


class DatasetSource(Protocol):
    """Loads the competition files."""

    def load(self) -> Dataset:
        """Read labels, test ids, cameras and photos."""
        ...


@runtime_checkable
class FeatureExtractor(Protocol):
    """Turns one photo into a fixed-length feature vector."""

    @property
    def name(self) -> str:
        """Stable identifier covering every parameter; used as the cache key."""
        ...

    def extract(self, photo: Photo) -> FloatArray:
        """Feature vector of one photo (1-D, finite)."""
        ...


@runtime_checkable
class CurveModel(Protocol):
    """Regresses grading curves on features. Outputs may be invalid curves; the caller repairs them."""

    @property
    def name(self) -> str:
        """Human-readable description including hyper-parameters."""
        ...

    def fit(self, features: FloatArray, curves: FloatArray, groups: GroupArray | None = None) -> CurveModel:
        """Fit on (n, d) features and (n, 11) curves, optionally balancing by site labels; returns self."""
        ...

    def predict(self, features: FloatArray) -> FloatArray:
        """Raw (n, 11) curve predictions."""
        ...


class ModelFactory(Protocol):
    """Builds a fresh, unfitted model; called once per fold."""

    def __call__(self) -> CurveModel: ...

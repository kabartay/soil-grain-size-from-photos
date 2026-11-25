"""Fit a curve model on training photos and predict samples: the one path shared by cross-validation and submissions.

Two training units are supported (:class:`Unit`): one row per sample (the mean of its photos' feature vectors) or
one row per photo (labelled with its sample's curve, predictions aggregated per sample by :class:`Aggregate`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from soilgsd.application.ports import CurveModel, FloatArray, PhotoFeatures
from soilgsd.domain.errors import ConfigurationError, DataError
from soilgsd.domain.grid import repair
from soilgsd.domain.metric import pointwise_median
from soilgsd.domain.samples import site_groups


class Unit(StrEnum):
    """What one training row is."""

    SAMPLE = "sample"
    PHOTO = "photo"


class Aggregate(StrEnum):
    """How per-photo predictions become one sample prediction (``Unit.PHOTO`` only)."""

    MEDIAN = "median"
    MEAN = "mean"

    def reduce(self, curves: FloatArray) -> FloatArray:
        """Combine (n_photos, 11) repaired curves into one curve; both reductions keep curves valid."""
        return pointwise_median(curves) if self is Aggregate.MEDIAN else curves.mean(axis=0)


@dataclass(frozen=True)
class FitOptions:
    """How photos become training rows, how photo predictions become a sample prediction, and whether models
    balance training sites (``balance``: site labels from :func:`~soilgsd.domain.samples.site_groups` are passed to
    ``fit``)."""

    unit: Unit = Unit.SAMPLE
    aggregate: Aggregate = Aggregate.MEDIAN
    balance: bool = False

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "unit", Unit(self.unit))
            object.__setattr__(self, "aggregate", Aggregate(self.aggregate))
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from None


def sample_means(
    features: PhotoFeatures, sample_ids: Sequence[str], cameras: Sequence[str] | None = None
) -> tuple[FloatArray, list[str]]:
    """Mean feature vector per sample over its photos (only ``cameras``, if given); photo-less samples are dropped."""
    rows: list[FloatArray] = []
    kept: list[str] = []
    for sid in sample_ids:
        index = features.rows([sid], cameras)
        if len(index):
            rows.append(features.values[index].mean(axis=0))
            kept.append(sid)
    return np.asarray(rows, dtype=np.float64).reshape(len(kept), features.width), kept


def fit_model(
    model: CurveModel,
    features: PhotoFeatures,
    sample_ids: Sequence[str],
    curves: FloatArray,
    options: FitOptions,
    cameras: Sequence[str] | None = None,
) -> CurveModel:
    """Fit ``model`` on the photos of ``sample_ids`` whose labels are ``curves`` (row-aligned with the ids).

    Raises:
        ConfigurationError: ``curves`` is not row-aligned with ``sample_ids``.
        DataError: no training photo is left after the camera filter.
    """
    if len(curves) != len(sample_ids):
        raise ConfigurationError(f"{len(curves)} curves for {len(sample_ids)} sample ids")
    label = dict(zip(sample_ids, curves, strict=True))
    kept: list[str] = []
    index = np.empty(0, dtype=np.intp)
    if options.unit is Unit.SAMPLE:
        x, kept = sample_means(features, sample_ids, cameras)
        y = np.asarray([label[s] for s in kept], dtype=np.float64)
    else:
        index = features.rows(sample_ids, cameras)
        x = features.values[index]
        y = np.asarray([label[features.photos[i].sample_id] for i in index], dtype=np.float64)
    if not len(x):
        raise DataError(f"no training photos for {len(sample_ids)} samples with cameras {cameras}")
    if not options.balance:
        return model.fit(x, y)
    site_of = site_groups(list(sample_ids))
    row_ids = kept if options.unit is Unit.SAMPLE else [features.photos[i].sample_id for i in index]
    return model.fit(x, y, np.asarray([site_of[s] for s in row_ids], dtype=np.int_))


def predict_samples(
    model: CurveModel,
    features: PhotoFeatures,
    sample_ids: Sequence[str],
    options: FitOptions,
    cameras: Sequence[str] | None = None,
) -> dict[str, FloatArray]:
    """Repaired curve per sample id that has at least one photo (taken by ``cameras``, if given)."""
    out: dict[str, FloatArray] = {}
    for sid in sample_ids:
        index = features.rows([sid], cameras)
        if not len(index):
            continue
        if options.unit is Unit.SAMPLE:
            raw = model.predict(features.values[index].mean(axis=0, keepdims=True))[0]
        else:
            raw = options.aggregate.reduce(repair(model.predict(features.values[index])))
        out[sid] = repair(raw)
    return out

"""Fit a curve model on training photos and predict samples: the one path used by CV and by submissions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from soilgsd.application.ports import CurveModel, PhotoFeatures
from soilgsd.domain.grid import repair
from soilgsd.domain.metric import pointwise_median


@dataclass(frozen=True)
class FitOptions:
    """How photos become training rows and how photo predictions become a sample prediction.

    Attributes:
        unit: ``"photo"`` trains one row per photo (labelled with its sample's curve);
            ``"sample"`` trains one row per sample on the mean photo feature vector.
        aggregate: ``"median"`` or ``"mean"`` of per-photo predictions (``unit="photo"`` only).
    """

    unit: str = "sample"
    aggregate: str = "median"


def _sample_rows(features: PhotoFeatures, sample_ids: Sequence[str], cameras: Sequence[str] | None):
    """Mean feature vector per sample, over its photos (restricted to ``cameras`` if given)."""
    out, kept = [], []
    for sid in sample_ids:
        rows = features.rows([sid], cameras)
        if len(rows):
            out.append(features.values[rows].mean(axis=0))
            kept.append(sid)
    return np.asarray(out), kept


def fit_model(
    model: CurveModel,
    features: PhotoFeatures,
    sample_ids: Sequence[str],
    curves: np.ndarray,
    options: FitOptions,
    cameras: Sequence[str] | None = None,
) -> CurveModel:
    """Fit ``model`` on the photos of ``sample_ids`` (labels ``curves``, row-aligned with the ids)."""
    label = {sid: curves[i] for i, sid in enumerate(sample_ids)}
    if options.unit == "sample":
        x, kept = _sample_rows(features, sample_ids, cameras)
        y = np.asarray([label[s] for s in kept])
    elif options.unit == "photo":
        rows = features.rows(sample_ids, cameras)
        x = features.values[rows]
        y = np.asarray([label[features.photos[r].sample_id] for r in rows])
    else:
        raise ValueError(f"unknown unit {options.unit!r}")
    return model.fit(x, y)


def predict_samples(
    model: CurveModel,
    features: PhotoFeatures,
    sample_ids: Sequence[str],
    options: FitOptions,
    cameras: Sequence[str] | None = None,
) -> dict[str, np.ndarray]:
    """Repaired curve per sample id that has at least one usable photo."""
    out: dict[str, np.ndarray] = {}
    for sid in sample_ids:
        rows = features.rows([sid], cameras)
        if not len(rows):
            continue
        if options.unit == "sample":
            raw = model.predict(features.values[rows].mean(axis=0, keepdims=True))[0]
        else:
            per_photo = repair(model.predict(features.values[rows]))
            raw = pointwise_median(per_photo) if options.aggregate == "median" else per_photo.mean(axis=0)
        out[sid] = repair(raw)
    return out

"""Cross-validation schemes and the paired comparison that decides adoption.

Three schemes (:class:`Scheme`), each scored per held-out (sample, camera) unit with the competition metric:

- ``loso``: leave one soil out (24 folds). Optimistic: soils from one site look alike.
- ``site``: leave one site group out (:func:`soilgsd.domain.samples.site_groups`). The primary score, because every
  test soil comes from a site absent from training.
- ``camera``: leave one site group out *and* train only on the other cameras' photos, predicting the held-out soils
  from one camera at a time. A proxy for the train (Motorola, Samsung) to test (iPhone) camera shift.

Adoption rule (:func:`adoption`): the site-group bootstrap 95% interval of the ``site`` gain lies above zero and the
mean ``camera`` gain is not negative.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np

from soilgsd.application.ports import Dataset, FloatArray, ModelFactory, PhotoFeatures
from soilgsd.application.predict import FitOptions, fit_model, predict_samples
from soilgsd.domain.errors import ConfigurationError, DataError
from soilgsd.domain.metric import emd
from soilgsd.domain.samples import site_groups

ALL_CAMERAS = "all"
"""Camera label of units scored with every photo of the sample."""


class Scheme(StrEnum):
    """Cross-validation scheme."""

    LOSO = "loso"
    SITE = "site"
    CAMERA = "camera"


@dataclass(frozen=True)
class UnitScore:
    """Held-out prediction for one sample, from one camera's photos or from all of them."""

    sample_id: str
    camera: str
    pred: FloatArray
    emd: float


@dataclass
class Scored:
    """Held-out predictions of one scheme."""

    scheme: Scheme
    units: list[UnitScore] = field(default_factory=list)

    @property
    def mean(self) -> float:
        """Mean EMD over units: the competition score under this scheme (NaN when empty)."""
        return float(np.mean([u.emd for u in self.units])) if self.units else float("nan")

    def by_key(self) -> dict[tuple[str, str], float]:
        """EMD keyed by (sample_id, camera)."""
        return {(u.sample_id, u.camera): u.emd for u in self.units}

    def worst(self, n: int = 3) -> list[UnitScore]:
        """The ``n`` units with the largest EMD."""
        return sorted(self.units, key=lambda u: u.emd, reverse=True)[:n]

    def to_json(self) -> dict[str, Any]:
        """Serialisable form stored in ``runs/<name>.json``."""
        return {
            "scheme": str(self.scheme),
            "mean": self.mean,
            "units": [
                {
                    "sample_id": u.sample_id,
                    "camera": u.camera,
                    "emd": u.emd,
                    "pred": [round(float(v), 4) for v in u.pred],
                }
                for u in self.units
            ],
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Scored:
        """Inverse of :meth:`to_json`.

        Raises:
            DataError: a key is missing or a value has the wrong type.
        """
        try:
            units = [
                UnitScore(
                    str(u["sample_id"]), str(u["camera"]), np.asarray(u["pred"], dtype=np.float64), float(u["emd"])
                )
                for u in data["units"]
            ]
            return cls(Scheme(data["scheme"]), units)
        except (KeyError, TypeError, ValueError) as exc:
            raise DataError(f"malformed run record: {exc!r}") from None


def folds(dataset: Dataset, scheme: Scheme) -> list[list[str]]:
    """Held-out sample lists of a scheme; sorted and deterministic."""
    ids = list(dataset.train_ids)
    if scheme is Scheme.LOSO:
        return [[s] for s in sorted(ids)]
    groups = site_groups(ids)
    return [sorted(s for s in ids if groups[s] == g) for g in sorted(set(groups.values()))]


def cross_validate(
    dataset: Dataset,
    features: PhotoFeatures,
    factory: ModelFactory,
    scheme: Scheme,
    options: FitOptions | None = None,
) -> Scored:
    """Held-out predictions and EMD for every training soil under ``scheme``; a fresh model per fit."""
    scheme = Scheme(scheme)
    options = options or FitOptions()
    result = Scored(scheme)
    cameras = sorted({p.camera.name for p in features.photos if p.sample_id in dataset.train_ids})
    for held in folds(dataset, scheme):
        train_ids = [s for s in dataset.train_ids if s not in held]
        curves = dataset.curves_of(train_ids)
        plans: list[tuple[str, list[str] | None, list[str] | None]]
        if scheme is Scheme.CAMERA:
            plans = [(c, [o for o in cameras if o != c], [c]) for c in cameras]
        else:
            plans = [(ALL_CAMERAS, None, None)]
        for label, fit_cameras, test_cameras in plans:
            if test_cameras is not None and not len(features.rows(held, test_cameras)):
                continue
            model = fit_model(factory(), features, train_ids, curves, options, fit_cameras)
            for sid, pred in predict_samples(model, features, held, options, test_cameras).items():
                result.units.append(UnitScore(sid, label, pred, float(emd(dataset.curve_of(sid), pred))))
    return result


@dataclass(frozen=True)
class Comparison:
    """Paired comparison of a baseline run ``a`` and a candidate ``b`` on the units both scored.

    Attributes:
        gain: mean EMD of ``a`` minus that of ``b``; positive when the candidate is better.
        ci_low, ci_high: 95% bootstrap interval of ``gain`` (site groups resampled).
        groups_better: site groups whose summed EMD the candidate lowers.
    """

    n_units: int
    mean_a: float
    mean_b: float
    gain: float
    ci_low: float
    ci_high: float
    groups_better: int
    groups_total: int

    @property
    def significant(self) -> bool:
        """The whole 95% interval of the gain lies above zero."""
        return self.ci_low > 0


def compare(a: Scored, b: Scored, group_of: Mapping[str, int], n_boot: int = 10_000, seed: int = 0) -> Comparison:
    """Paired bootstrap of baseline ``a`` against candidate ``b``, resampling whole site groups.

    Soils of one site are not independent, so the unit of resampling is the site group.

    Raises:
        ConfigurationError: ``n_boot`` < 100.
        DataError: the runs share no unit, or a sample has no site group.
    """
    if n_boot < 100:
        raise ConfigurationError(f"n_boot must be at least 100, got {n_boot}")
    ua, ub = a.by_key(), b.by_key()
    keys = sorted(ua.keys() & ub.keys())
    if not keys:
        raise DataError(f"runs share no scored unit (schemes {a.scheme}, {b.scheme})")
    missing = {k[0] for k in keys} - set(group_of)
    if missing:
        raise DataError(f"no site group for {sorted(missing)}")
    diff = np.array([ua[k] - ub[k] for k in keys])
    groups = np.array([group_of[k[0]] for k in keys])
    labels = np.unique(groups)
    per_group = np.array([diff[groups == g].sum() for g in labels])
    counts = np.array([(groups == g).sum() for g in labels])
    pick = np.random.default_rng(seed).integers(0, len(labels), size=(n_boot, len(labels)))
    boot = per_group[pick].sum(axis=1) / counts[pick].sum(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return Comparison(
        n_units=len(keys),
        mean_a=float(np.mean([ua[k] for k in keys])),
        mean_b=float(np.mean([ub[k] for k in keys])),
        gain=float(diff.mean()),
        ci_low=float(low),
        ci_high=float(high),
        groups_better=int(np.sum(per_group > 0)),
        groups_total=len(labels),
    )


def blend_scored(runs: Sequence[Scored], weights: Sequence[float], dataset: Dataset) -> Scored:
    """Weighted mean of several runs' held-out curves on the units all of them scored, re-scored with the metric.

    A mean of valid curves is a valid curve, and the metric is computed afresh, so the result is an honest held-out
    score of the blend (its weights fixed in advance, not tuned on these units).

    Raises:
        ConfigurationError: no runs, mixed schemes, or weights that do not fit.
        DataError: the runs share no unit.
    """
    if not runs:
        raise ConfigurationError("nothing to blend")
    if len({r.scheme for r in runs}) != 1:
        raise ConfigurationError(f"cannot blend different schemes {sorted({r.scheme for r in runs})}")
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (len(runs),) or np.any(w < 0) or not w.sum() > 0:
        raise ConfigurationError(f"weights {list(weights)} do not fit {len(runs)} runs")
    tables = [{(u.sample_id, u.camera): u.pred for u in r.units} for r in runs]
    keys = sorted(set.intersection(*(set(t) for t in tables)))
    if not keys:
        raise DataError("the runs share no scored unit")
    out = Scored(runs[0].scheme)
    for key in keys:
        pred = np.tensordot(w / w.sum(), np.stack([t[key] for t in tables]), axes=1)
        out.units.append(UnitScore(key[0], key[1], pred, float(emd(dataset.curve_of(key[0]), pred))))
    return out


def adoption(site: Comparison, camera: Comparison | None) -> bool:
    """The adoption rule: a significant ``site`` gain and no mean loss on ``camera`` (when it was run)."""
    return site.significant and (camera is None or camera.gain >= 0)

"""Cross-validation schemes and the paired comparison that decides adoption.

Three schemes, each scored per held-out (sample, camera) unit with the competition metric:

- ``loso``: leave one soil out (24 folds). Optimistic: soils from one site look alike.
- ``site``: leave one site group out (:func:`soilgsd.domain.samples.site_groups`). The primary score; every
  test soil is from a site absent from training.
- ``camera``: leave one site group out *and* train only on the other cameras' photos, predicting the held-out
  soils from one camera at a time. Proxies the train (Motorola, Samsung) to test (iPhone) camera shift.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from soilgsd.application.ports import Dataset, ModelFactory, PhotoFeatures
from soilgsd.application.predict import FitOptions, fit_model, predict_samples
from soilgsd.domain.metric import emd
from soilgsd.domain.samples import site_groups

SCHEMES = ("loso", "site", "camera")


@dataclass
class Scored:
    """Held-out predictions of one scheme: one row per (sample, camera) unit."""

    scheme: str
    units: list[tuple[str, str]] = field(default_factory=list)  # (sample_id, camera or "all")
    preds: list[np.ndarray] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)

    @property
    def mean(self) -> float:
        """Mean EMD over units (the competition score of this scheme)."""
        return float(np.mean(self.scores)) if self.scores else float("nan")

    def to_json(self) -> dict:
        """Serialisable form for ``runs/<name>.json``."""
        return {
            "scheme": self.scheme,
            "mean": self.mean,
            "units": [
                {"sample_id": s, "camera": c, "emd": e, "pred": [round(float(v), 4) for v in p]}
                for (s, c), p, e in zip(self.units, self.preds, self.scores, strict=True)
            ],
        }


def folds(dataset: Dataset, scheme: str) -> list[list[str]]:
    """Held-out sample lists for a scheme (sorted, deterministic)."""
    ids = list(dataset.train_ids)
    if scheme == "loso":
        return [[s] for s in sorted(ids)]
    if scheme in {"site", "camera"}:
        groups = site_groups(ids)
        return [sorted(s for s in ids if groups[s] == g) for g in sorted(set(groups.values()))]
    raise ValueError(f"unknown scheme {scheme!r}")


def cross_validate(
    dataset: Dataset,
    features: PhotoFeatures,
    factory: ModelFactory,
    scheme: str,
    options: FitOptions | None = None,
) -> Scored:
    """Held-out predictions and EMD for every training soil under ``scheme``."""
    options = options or FitOptions()
    result = Scored(scheme)
    all_cameras = sorted({p.camera.name for p in features.photos if p.sample_id in dataset.train_ids})
    for held in folds(dataset, scheme):
        train_ids = [s for s in dataset.train_ids if s not in held]
        curves = np.asarray([dataset.curve_of(s) for s in train_ids])
        camera_sets: list[tuple[str, list[str] | None, list[str] | None]]
        if scheme == "camera":
            camera_sets = [(c, [o for o in all_cameras if o != c], [c]) for c in all_cameras]
        else:
            camera_sets = [("all", None, None)]
        for label, fit_cams, test_cams in camera_sets:
            if test_cams is not None and not len(features.rows(held, test_cams)):
                continue
            model = fit_model(factory(), features, train_ids, curves, options, fit_cams)
            preds = predict_samples(model, features, held, options, test_cams)
            for sid, pred in preds.items():
                result.units.append((sid, label))
                result.preds.append(pred)
                result.scores.append(float(emd(dataset.curve_of(sid), pred)))
    return result


@dataclass(frozen=True)
class Comparison:
    """Paired comparison of two runs on the units both scored."""

    n_units: int
    mean_a: float
    mean_b: float
    gain: float  # mean_a - mean_b; positive when b is better (lower EMD)
    ci_low: float
    ci_high: float
    groups_better: int
    groups_total: int

    @property
    def adopt(self) -> bool:
        """Adoption rule: the 95% CI of the gain lies above zero and b wins at least half the site groups."""
        return self.ci_low > 0 and 2 * self.groups_better >= self.groups_total


def compare(a: dict, b: dict, group_of: dict[str, int], n_boot: int = 10_000, seed: int = 0) -> Comparison:
    """Paired site-group bootstrap of ``a`` (baseline run json) against ``b`` (candidate).

    Resamples whole site groups, since soils of one site are not independent.
    """
    ua = {(u["sample_id"], u["camera"]): u["emd"] for u in a["units"]}
    ub = {(u["sample_id"], u["camera"]): u["emd"] for u in b["units"]}
    keys = sorted(set(ua) & set(ub))
    if not keys:
        raise ValueError("no common units")
    diff = np.array([ua[k] - ub[k] for k in keys])
    groups = np.array([group_of[k[0]] for k in keys])
    labels = np.unique(groups)
    per_group = np.array([diff[groups == g].sum() for g in labels])
    counts = np.array([(groups == g).sum() for g in labels])
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(labels), size=(n_boot, len(labels)))
    boot = per_group[pick].sum(axis=1) / counts[pick].sum(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    better = int(np.sum(per_group > 0))
    return Comparison(
        n_units=len(keys),
        mean_a=float(np.mean([ua[k] for k in keys])),
        mean_b=float(np.mean([ub[k] for k in keys])),
        gain=float(diff.mean()),
        ci_low=float(low),
        ci_high=float(high),
        groups_better=better,
        groups_total=len(labels),
    )


def summarise(results: Sequence[Scored]) -> dict[str, float]:
    """Scheme -> mean EMD."""
    return {r.scheme: r.mean for r in results}

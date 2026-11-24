"""Cross-validation schemes and the paired comparison, on a synthetic dataset where the feature is the answer."""

import numpy as np
import pytest

from soilgsd.adapters.models import KnnMedian, MedianCurve, RidgeLogitPca
from soilgsd.application.ports import Dataset, PhotoFeatures
from soilgsd.application.predict import FitOptions
from soilgsd.application.validation import compare, cross_validate, folds
from soilgsd.domain.grid import is_valid
from soilgsd.domain.samples import Camera, Photo

CAMS = [Camera("A", 100, 100, 1.0), Camera("B", 100, 100, 1.0)]


def _toy() -> tuple[Dataset, PhotoFeatures]:
    rng = np.random.default_rng(0)
    ids = [f"H{100 + 20 * i}" for i in range(10)]  # gap 20: every soil its own site
    d50 = np.linspace(-2, 1.5, 10)  # log10 median diameter
    sizes = np.log10([0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2, 6.3, 20, 63, 200])
    curves = 100 / (1 + np.exp(-(sizes[None, :] - d50[:, None]) * 2.5))
    curves[:, -1] = 100.0
    photos, rows = [], []
    for sid, d in zip(ids, d50, strict=True):
        for cam in CAMS:
            photos.append(Photo(f"/x/{cam.name}_{sid}.jpg", cam, sid))
            rows.append([d + rng.normal(0, 0.05), rng.normal()])
    return Dataset(tuple(ids), curves, (), tuple(photos)), PhotoFeatures(tuple(photos), np.asarray(rows))


@pytest.mark.parametrize("scheme", ["loso", "site", "camera"])
def test_informative_model_beats_constant(scheme):
    dataset, table = _toy()
    base = cross_validate(dataset, table, MedianCurve, scheme)
    ridge = cross_validate(dataset, table, lambda: RidgeLogitPca(alpha=0.1, n_components=2), scheme)
    assert ridge.mean < 0.5 * base.mean
    assert all(is_valid(p) for p in ridge.preds)
    assert len(ridge.units) == (20 if scheme == "camera" else 10)


def test_photo_unit_and_knn():
    dataset, table = _toy()
    scored = cross_validate(dataset, table, lambda: KnnMedian(k=2), "loso", FitOptions(unit="photo"))
    assert len(scored.scores) == 10 and all(is_valid(p) for p in scored.preds)


def test_folds_are_disjoint_and_complete():
    dataset, _ = _toy()
    held = [s for f in folds(dataset, "site") for s in f]
    assert sorted(held) == sorted(dataset.train_ids)


def test_compare_detects_a_clear_gain():
    dataset, table = _toy()
    a = cross_validate(dataset, table, MedianCurve, "loso").to_json()
    b = cross_validate(dataset, table, lambda: RidgeLogitPca(alpha=0.1, n_components=2), "loso").to_json()
    groups = {s: i for i, s in enumerate(dataset.train_ids)}
    result = compare(a, b, groups, n_boot=2000)
    assert result.gain > 0 and result.ci_low > 0 and result.adopt
    assert compare(a, a, groups, n_boot=200).adopt is False

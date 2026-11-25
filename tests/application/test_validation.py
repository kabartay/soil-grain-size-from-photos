"""Cross-validation schemes, fitting options and the paired comparison, on a synthetic dataset whose first feature
is the answer."""

import numpy as np
import pytest

from soilgsd.adapters.models import KnnMedian, MedianCurve, RidgeLogitPca
from soilgsd.application.ports import Dataset, PhotoFeatures
from soilgsd.application.predict import FitOptions, Unit, fit_model
from soilgsd.application.validation import Scheme, Scored, adoption, compare, cross_validate, folds
from soilgsd.domain.errors import ConfigurationError, DataError
from soilgsd.domain.grid import SIZES_MM, is_valid
from soilgsd.domain.samples import Camera, Photo

CAMS = [Camera("A", 100, 100, 1.0), Camera("B", 100, 100, 1.0)]


def _toy() -> tuple[Dataset, PhotoFeatures]:
    rng = np.random.default_rng(0)
    ids = [f"H{100 + 20 * i}" for i in range(10)]  # id gap 20: every soil is its own site
    d50 = np.linspace(-2, 1.5, 10)  # log10 median diameter
    sizes = np.log10(SIZES_MM)
    curves = 100 / (1 + np.exp(-(sizes[None, :] - d50[:, None]) * 2.5))
    curves[:, -1] = 100.0
    photos, rows = [], []
    for sid, d in zip(ids, d50, strict=True):
        for cam in CAMS:
            photos.append(Photo(f"/x/{cam.name}_{sid}.jpg", cam, sid))
            rows.append([d + rng.normal(0, 0.05), rng.normal()])
    return Dataset(tuple(ids), curves, (), tuple(photos)), PhotoFeatures(tuple(photos), np.asarray(rows))


@pytest.mark.parametrize("scheme", list(Scheme))
def test_informative_model_beats_constant(scheme):
    dataset, table = _toy()
    base = cross_validate(dataset, table, MedianCurve, scheme)
    ridge = cross_validate(dataset, table, lambda: RidgeLogitPca(alpha=0.1, n_components=2), scheme)
    assert ridge.mean < 0.5 * base.mean
    assert all(is_valid(u.pred) for u in ridge.units)
    assert len(ridge.units) == (20 if scheme is Scheme.CAMERA else 10)


def test_photo_unit_and_knn():
    dataset, table = _toy()
    scored = cross_validate(dataset, table, lambda: KnnMedian(k=2), Scheme.LOSO, FitOptions(unit=Unit.PHOTO))
    assert len(scored.units) == 10 and all(is_valid(u.pred) for u in scored.units)


def test_folds_are_disjoint_and_complete():
    dataset, _ = _toy()
    for scheme in Scheme:
        held = [s for fold in folds(dataset, scheme) for s in fold]
        assert sorted(held) == sorted(dataset.train_ids)


def test_scored_json_roundtrip():
    dataset, table = _toy()
    scored = cross_validate(dataset, table, MedianCurve, Scheme.SITE)
    again = Scored.from_json(scored.to_json())
    assert again.scheme is Scheme.SITE and again.by_key() == scored.by_key()
    with pytest.raises(DataError):
        Scored.from_json({"scheme": "site"})


def test_compare_and_adoption():
    dataset, table = _toy()
    a = cross_validate(dataset, table, MedianCurve, Scheme.SITE)
    b = cross_validate(dataset, table, lambda: RidgeLogitPca(alpha=0.1, n_components=2), Scheme.SITE)
    groups = {s: i for i, s in enumerate(dataset.train_ids)}
    result = compare(a, b, groups, n_boot=2000)
    assert result.gain > 0 and result.significant and adoption(result, None)
    same = compare(a, a, groups, n_boot=200)
    assert not same.significant and not adoption(same, None)
    assert not adoption(result, compare(b, a, groups, n_boot=200))  # camera got worse
    with pytest.raises(ConfigurationError):
        compare(a, b, groups, n_boot=10)
    with pytest.raises(DataError):
        compare(a, b, {})


def test_fit_options_and_fit_errors():
    dataset, table = _toy()
    assert FitOptions(unit="photo").unit is Unit.PHOTO  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError):
        FitOptions(unit="pixel")  # type: ignore[arg-type]
    with pytest.raises(DataError):
        fit_model(MedianCurve(), table, dataset.train_ids, dataset.train_curves, FitOptions(), cameras=["Z"])
    with pytest.raises(ConfigurationError):
        fit_model(MedianCurve(), table, dataset.train_ids, dataset.train_curves[:3], FitOptions())


def test_dataset_and_features_validate():
    dataset, table = _toy()
    with pytest.raises(DataError):
        Dataset(("A", "A"), np.zeros((2, 11)), (), ())
    with pytest.raises(DataError):
        Dataset(("A",), np.zeros((1, 10)), (), ())
    with pytest.raises(DataError):
        dataset.curve_of("nope")
    with pytest.raises(DataError):
        PhotoFeatures(table.photos, table.values[:-1])
    bad = table.values.copy()
    bad[0, 0] = np.nan
    with pytest.raises(DataError):
        PhotoFeatures(table.photos, bad)
    assert table.hstack(table).width == 2 * table.width

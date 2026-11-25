"""Submission files, image scaling, texture features, the feature cache and models; the last test needs the
competition files."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from soilgsd.adapters.feature_cache import FeatureCache
from soilgsd.adapters.images import PhotoScaler, ScaleSpec, open_photo
from soilgsd.adapters.models import Blend, KnnMedian, MedianCurve, RidgeLogitPca
from soilgsd.adapters.submission import check_submission, write_submission
from soilgsd.adapters.texture import TextureFeatures
from soilgsd.domain.errors import ConfigurationError, DataError, NotFittedError
from soilgsd.domain.grid import N_POINTS
from soilgsd.domain.samples import Camera, Photo

DATA = Path("data/raw")
needs_data = pytest.mark.skipif(not (DATA / "Training_labels_updated.csv").exists(), reason="no data/raw")


def _jpeg(path: Path, shape: tuple[int, int], seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (*shape, 3), dtype=np.uint8)).save(path)
    return path


def test_submission_roundtrip_and_rejections(tmp_path):
    ids = ["A", "B"]
    curves = np.array([np.r_[np.linspace(0, 90, 10), 100.0]] * 2)
    path = tmp_path / "s.csv"
    write_submission(path, ids, curves)
    assert check_submission(path, ids) == []
    assert check_submission(path, ["A", "B", "C"])  # missing id
    curves[1, 3] = 99.0  # non-monotone
    write_submission(path, ids, curves)
    assert any("B" in p for p in check_submission(path, ids))
    path.write_text("sample_id,x\nA,1\n")
    assert check_submission(path, ids)[0].startswith("header")
    with pytest.raises(ConfigurationError):
        write_submission(path, ["A"], curves)
    with pytest.raises(DataError):
        check_submission(tmp_path / "missing.csv", ids)


def test_scaling_uses_effective_ppm(tmp_path):
    src = _jpeg(tmp_path / "Cam_X_01.jpg", (400, 1000))
    photo = Photo(str(src), Camera("Cam", 2000, 800, 20.0), "X")  # stored at half size -> 10 px/mm
    scaler = PhotoScaler(ScaleSpec(target_ppm=5.0, crop=0.5), cache_root=tmp_path / "cache")
    out = scaler.load(photo)
    assert out.shape == (100, 250, 3)  # 500 x 200 crop, halved
    assert scaler.cache_path(photo).exists()
    scaler.cache_path(photo).write_bytes(b"corrupt")
    assert scaler.load(photo).shape == (100, 250, 3)  # corrupt cache entry rebuilt


def test_bad_inputs_raise(tmp_path):
    (tmp_path / "bad.jpg").write_bytes(b"not an image")
    with pytest.raises(DataError):
        open_photo(tmp_path / "bad.jpg")
    with pytest.raises(ConfigurationError):
        ScaleSpec(crop=0)
    with pytest.raises(ConfigurationError):
        TextureFeatures(spectrum_cpmm=(0.1, 5.0))  # above Nyquist at 4.5 px/mm


def test_texture_features_and_cache(tmp_path):
    src = _jpeg(tmp_path / "Cam_X_01.jpg", (600, 800), seed=1)
    photo = Photo(str(src), Camera("Cam", 800, 600, 4.5), "X")
    extractor = TextureFeatures(scaler=PhotoScaler(ScaleSpec(target_ppm=4.5, crop=1.0), cache_root=tmp_path))
    values = extractor.extract(photo)
    assert values.shape == (extractor.width,) and np.all(np.isfinite(values))
    cache = FeatureCache(extractor, workers=1, cache_root=tmp_path)
    first = cache.features([photo])
    assert cache.path.exists()
    assert np.array_equal(cache.features([photo]).values, first.values)  # served from disk
    assert TextureFeatures(with_colour=True).name != TextureFeatures().name


@pytest.mark.parametrize(
    "model", [MedianCurve(), KnnMedian(k=3), RidgeLogitPca(alpha=1.0), Blend([MedianCurve(), KnnMedian(2)])]
)
def test_models_contract(model):
    rng = np.random.default_rng(2)
    x = rng.normal(size=(12, 4))
    y = np.sort(rng.uniform(0, 100, size=(12, N_POINTS)), axis=1)
    y[:, -1] = 100.0
    with pytest.raises(NotFittedError):
        model.predict(x)
    assert model.fit(x, y) is model
    assert model.predict(x[:3]).shape == (3, N_POINTS)
    with pytest.raises(ConfigurationError):
        model.predict(x[:, :2])
    with pytest.raises(ConfigurationError):
        model.fit(x, y[:5])


def test_model_parameters_validated():
    with pytest.raises(ConfigurationError):
        KnnMedian(k=0)
    with pytest.raises(ConfigurationError):
        RidgeLogitPca(alpha=-1)
    with pytest.raises(ConfigurationError):
        Blend([MedianCurve()], weights=[1.0, 2.0])


@pytest.mark.data
@needs_data
def test_competition_files_load():
    from soilgsd.adapters.files import KaggleFiles

    dataset = KaggleFiles(DATA).load()
    assert len(dataset.train_ids) == 24 and len(dataset.test_ids) == 10
    assert len(dataset.photos) == 162
    assert {p.camera.name for p in dataset.photos if p.sample_id in dataset.test_ids} == {"iPhone 14", "iPhone 16"}


def test_missing_data_folder_raises(tmp_path):
    from soilgsd.adapters.files import KaggleFiles

    with pytest.raises(DataError):
        KaggleFiles(tmp_path).load()


def test_site_balancing():
    from soilgsd.adapters.models import site_weights

    groups = np.array([0, 0, 0, 1])
    w = site_weights(groups)
    assert w[3] == pytest.approx(3 * w[0]) and w.mean() == pytest.approx(1.0)
    assert np.allclose(site_weights(groups, power=0.0), 1.0)
    x = np.array([[0.0], [0.1], [0.2], [5.0]])
    y = np.array([np.r_[np.linspace(5 * i, 90, 10), 100.0] for i in range(4)])
    knn = KnnMedian(k=2, max_per_site=1).fit(x, y, groups)
    assert knn.neighbours(np.array([0.0, 0.01, 0.04, 25.0])) == [0, 3]  # one per site
    assert KnnMedian(k=2).fit(x, y).neighbours(np.array([0.0, 0.01, 0.04, 25.0])) == [0, 1]
    with pytest.raises(ConfigurationError):
        RidgeLogitPca().fit(x, y, groups[:2])
    assert RidgeLogitPca(alpha=1.0).fit(x, y, groups).predict(x).shape == (4, N_POINTS)


def test_texture_groups(tmp_path):
    full = TextureFeatures()
    subset = TextureFeatures(groups=("grad", "std"))
    assert subset.groups == ("std", "grad") and subset.width == 12 and full.width == 29
    assert "_g" not in full.name and subset.name.endswith("_gstd-grad")
    with pytest.raises(ConfigurationError):
        TextureFeatures(groups=("colour",))
    src = _jpeg(tmp_path / "Cam_X_01.jpg", (300, 400), seed=3)
    photo = Photo(str(src), Camera("Cam", 400, 300, 4.5), "X")
    scaler = PhotoScaler(ScaleSpec(target_ppm=4.5, crop=1.0), cache_root=tmp_path)
    a = TextureFeatures(scaler=scaler).extract(photo)
    b = TextureFeatures(scaler=scaler, groups=("std", "grad")).extract(photo)
    assert np.allclose(b, a[7:19])  # std (6) and grad (6) follow the 7 DoG bands

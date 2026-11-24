"""Submission files, image scaling and texture features; the last tests need the competition files."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from soilgsd.adapters.images import ScaleSpec, scaled_photo
from soilgsd.adapters.submission import check_submission, write_submission
from soilgsd.adapters.texture import TextureFeatures
from soilgsd.domain.samples import Camera, Photo

DATA = Path("data/raw")
needs_data = pytest.mark.skipif(not (DATA / "Training_labels_updated.csv").exists(), reason="no data/raw")


def test_submission_roundtrip(tmp_path):
    ids = ["A", "B"]
    curves = np.array([np.r_[np.linspace(0, 90, 10), 100.0]] * 2)
    path = tmp_path / "s.csv"
    write_submission(path, ids, curves)
    assert check_submission(path, ids) == []
    assert check_submission(path, ["A", "B", "C"])  # missing id
    curves[1, 3] = 99.0  # non-monotone
    write_submission(path, ids, curves)
    assert any("B" in p for p in check_submission(path, ids))


def test_scaling_uses_effective_ppm(tmp_path):
    rng = np.random.default_rng(0)
    src = tmp_path / "Cam_X_01.jpg"
    Image.fromarray(rng.integers(0, 255, (400, 1000, 3), dtype=np.uint8)).save(src)
    camera = Camera("Cam", 2000, 800, 20.0)  # stored at half size -> 10 px/mm
    photo = Photo(str(src), camera, "X")
    out = scaled_photo(photo, ScaleSpec(target_ppm=5.0, crop=0.5), cache=tmp_path / "cache")
    assert out.shape == (100, 250, 3)  # 500 x 200 crop, halved
    assert (tmp_path / "cache").exists()


def test_texture_features_are_finite(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    src = tmp_path / "Cam_X_01.jpg"
    Image.fromarray(rng.integers(0, 255, (600, 800, 3), dtype=np.uint8)).save(src)
    monkeypatch.setattr("soilgsd.adapters.images.CACHE_ROOT", tmp_path)
    photo = Photo(str(src), Camera("Cam", 800, 600, 4.5), "X")
    extractor = TextureFeatures(spec=ScaleSpec(target_ppm=4.5, crop=1.0))
    values = extractor.extract(photo)
    assert values.ndim == 1 and np.all(np.isfinite(values))


@pytest.mark.data
@needs_data
def test_competition_files_load():
    from soilgsd.adapters.files import KaggleFiles

    dataset = KaggleFiles(DATA).load()
    assert len(dataset.train_ids) == 24 and len(dataset.test_ids) == 10
    assert len(dataset.photos) == 162
    assert {p.camera.name for p in dataset.photos if p.sample_id in dataset.test_ids} == {"iPhone 14", "iPhone 16"}

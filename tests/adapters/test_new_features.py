"""Granulometry, deep-feature tiling and run/submission blending."""

import numpy as np
import pytest

from soilgsd.adapters.deep import DeepFeatures, tile_origins
from soilgsd.adapters.granulometry import GranulometryFeatures, flatten, pattern_spectrum
from soilgsd.application.validation import Scheme, Scored, UnitScore, blend_scored
from soilgsd.domain.errors import ConfigurationError, DataError
from soilgsd.domain.metric import emd


def _blobs(size_px: int, seed: int = 0) -> np.ndarray:
    """Dark background with bright squares of side ``size_px``, standardised."""
    rng = np.random.default_rng(seed)
    img = np.zeros((400, 400), dtype=np.float32)
    for _ in range(60):
        r, c = rng.integers(0, 400 - size_px, 2)
        img[r : r + size_px, c : c + size_px] = 1.0
    return (img - img.mean()) / img.std()


def test_pattern_spectrum_peaks_at_grain_size():
    sizes = (2.0, 4.0, 8.0, 16.0)  # mm at 1 px/mm -> 2..16 px squares
    small = np.exp(pattern_spectrum(_blobs(3), 1.0, sizes)[:4])
    large = np.exp(pattern_spectrum(_blobs(12), 1.0, sizes)[:4])
    assert np.argmax(small) == 1  # 3 px grains vanish between the 2 and 4 px openings
    assert np.argmax(large) == 3  # 12 px grains vanish between the 8 and 16 px openings


def test_flatten_removes_a_gradient():
    ramp = np.tile(np.linspace(-3, 3, 200, dtype=np.float32), (200, 1))
    assert flatten(ramp, 1.0, 0.0) is ramp
    flat = flatten(ramp + _blobs(4)[:200, :200], 1.0, 10.0)
    assert abs(np.corrcoef(flat.ravel(), ramp.ravel())[0, 1]) < 0.1


def test_granulometry_validation():
    assert GranulometryFeatures().width == 19
    with pytest.raises(ConfigurationError):
        GranulometryFeatures(sizes_mm=(0.2, 1.0))  # under 2 px at 4.5 px/mm
    with pytest.raises(ConfigurationError):
        GranulometryFeatures(sizes_mm=(4.0, 2.0))


def test_tile_origins_cover_and_thin():
    origins = tile_origins(500, 900, 224, 160, 100)
    assert origins[0] == (0, 0) and all(r + 224 <= 500 and c + 224 <= 900 for r, c in origins)
    assert len(tile_origins(500, 900, 224, 160, 3)) == 3
    assert tile_origins(100, 100, 224, 160, 5) == [(0, 0)]
    with pytest.raises(ConfigurationError):
        DeepFeatures(tile_px=0)


def test_blend_scored_is_valid_and_rescored():
    from tests.application.test_validation import _toy

    dataset, _ = _toy()
    sid = dataset.train_ids[0]
    truth = dataset.curve_of(sid)
    low = np.clip(truth - 10, 0, 100)
    low[-1] = 100.0
    a = Scored(Scheme.SITE, [UnitScore(sid, "all", low, 0.0)])
    b = Scored(Scheme.SITE, [UnitScore(sid, "all", np.minimum(truth + 10, 100), 0.0)])
    blended = blend_scored([a, b], [1, 1], dataset)
    expected = (a.units[0].pred + b.units[0].pred) / 2
    assert np.allclose(blended.units[0].pred, expected)
    assert blended.units[0].emd == pytest.approx(float(emd(truth, expected)))  # re-scored, not copied
    with pytest.raises(ConfigurationError):
        blend_scored([a, Scored(Scheme.LOSO, a.units)], [1, 1], dataset)
    with pytest.raises(DataError):
        blend_scored([a, Scored(Scheme.SITE, [])], [1, 1], dataset)


def test_visible_quantile():
    from soilgsd.adapters.granulometry import visible_quantile_mm

    sizes = (1.0, 10.0, 100.0)
    feats = np.log(np.array([0.0001, 1.0, 0.0001, 0, 0, 0, 0.5]) + 1e-12)
    assert visible_quantile_mm(feats, sizes, 0.5) == pytest.approx(10**0.5, rel=0.05)
    with pytest.raises(ConfigurationError):
        visible_quantile_mm(feats, sizes, 1.5)


def test_glcm_separates_fine_from_coarse_texture():
    from soilgsd.adapters.cooccurrence import direction_offsets, glcm, glcm_stats, quantise

    fine, coarse = quantise(_blobs(2), 16), quantise(_blobs(12), 16)
    stats = {k: np.mean([glcm_stats(glcm(img, o, 16)) for o in direction_offsets(4)], axis=0)
             for k, img in (("fine", fine), ("coarse", coarse))}  # fmt: skip
    assert stats["coarse"][3] > stats["fine"][3]  # 4 px apart: still inside a 12 px grain, not a 2 px one
    matrix = glcm(fine, (0, 1), 16)
    assert np.isclose(matrix.sum(), 1.0) and np.allclose(matrix, matrix.T)
    with pytest.raises(ConfigurationError):
        glcm(fine, (0, 400), 16)


def test_lbp_codes_are_rotation_invariant_shares():
    from soilgsd.adapters.cooccurrence import LBP_BINS, lbp_histogram

    img = _blobs(6)
    shares = np.exp(lbp_histogram(img, 1.5))
    assert shares.shape == (LBP_BINS,) and np.isclose(shares.sum(), 1.0, atol=1e-4)
    assert np.allclose(lbp_histogram(np.rot90(img).copy(), 1.5), lbp_histogram(img, 1.5), atol=0.05)
    with pytest.raises(ConfigurationError):
        lbp_histogram(img, 0.5)


def test_cooccurrence_validation():
    from soilgsd.adapters.cooccurrence import CooccurrenceFeatures

    assert CooccurrenceFeatures().width == 4 * 5 + 10 * 2
    assert CooccurrenceFeatures(lbp_mm=()).width == 20
    for bad in ({"glcm_mm": (), "lbp_mm": ()}, {"glcm_mm": (2.0, 1.0)}, {"lbp_mm": (0.1,)}, {"levels": 1}):
        with pytest.raises(ConfigurationError):
            CooccurrenceFeatures(**bad)  # type: ignore[arg-type]

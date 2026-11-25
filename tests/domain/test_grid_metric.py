"""Support points, curve repair and the local metric."""

import numpy as np
import pytest

from soilgsd.domain.errors import ConfigurationError
from soilgsd.domain.grid import COLUMNS, LOG_WIDTHS, from_fractions, is_valid, repair, to_fractions
from soilgsd.domain.metric import emd, mean_emd, pointwise_median

UNIFORM = np.array([9.09, 18.18, 27.27, 36.36, 45.45, 54.55, 63.64, 72.73, 81.82, 90.91, 100.0])
F827 = np.array([9.4904, 19.3892, 47.6257, 89.5554, 99.8965, 99.9896, 100, 100, 100, 100, 100])


def test_grid_shape_and_weights():
    assert len(COLUMNS) == 11
    assert LOG_WIDTHS.shape == (10,)
    assert LOG_WIDTHS.sum() == pytest.approx(5.0)  # log10(200 / 0.002)


def test_metric_extremes():
    zero = np.r_[np.zeros(10), 100.0]
    full = np.full(11, 100.0)
    assert emd(full, zero) == pytest.approx(500.0)  # the documented upper bound
    assert emd(F827, F827) == 0.0


def test_metric_ignores_last_point_and_uses_left_endpoints():
    a = np.r_[np.zeros(10), 100.0]
    b = a.copy()
    b[0] = 10.0  # error only at 0.002 mm, weight log10(0.0063 / 0.002)
    assert emd(a, b) == pytest.approx(10.0 * np.log10(0.0063 / 0.002))
    c = a.copy()
    c[-1] = 50.0
    assert emd(a, c) == 0.0


def test_metric_hand_value():
    expected = sum(abs(t - p) * w for t, p, w in zip(F827[:-1], UNIFORM[:-1], LOG_WIDTHS, strict=True))
    assert mean_emd(F827[None], UNIFORM[None]) == pytest.approx(expected)


def test_repair_makes_valid_and_keeps_valid_curves():
    raw = np.array([[-5, 10, 8, 30, 120, 40, 50, 60, 70, 80, 90]], dtype=float)
    fixed = repair(raw)
    assert is_valid(fixed[0])
    assert np.allclose(repair(F827), F827)
    assert repair(F827).shape == (11,)


def test_repair_is_isotonic_l2():
    raw = np.array([0, 0, 0, 0, 0, 0, 0, 0, 30, 10, 100], dtype=float)
    assert repair(raw)[8:10] == pytest.approx([20, 20])


def test_fractions_roundtrip():
    assert np.allclose(from_fractions(to_fractions(F827[None])), F827[None])


def test_pointwise_median_is_monotone_and_weighted():
    curves = np.array([F827, UNIFORM, repair(np.linspace(0, 100, 11))])
    med = pointwise_median(curves)
    assert is_valid(med)
    assert np.allclose(pointwise_median(curves, np.array([10.0, 1.0, 1.0])), F827)


def test_shape_and_weight_errors():
    with pytest.raises(ConfigurationError):
        repair(np.zeros(10))
    with pytest.raises(ConfigurationError):
        emd(np.zeros(11), np.zeros((1, 11)))
    with pytest.raises(ConfigurationError):
        pointwise_median(np.array([F827]), np.array([0.0]))


def test_repair_handles_non_finite():
    raw = np.r_[np.nan, np.linspace(10, 90, 9), np.inf]
    assert is_valid(repair(raw))

"""The fixed physical rules of the second final pick."""

import numpy as np
import pytest

from soilgsd.domain.errors import ConfigurationError
from soilgsd.domain.grid import is_valid
from soilgsd.domain.priors import PriorRules, clean_sand, shift_coarser

SILTY_SAND = np.array([3.4, 7.7, 19.0, 45.6, 82.4, 96.3, 97.8, 99.2, 99.8, 99.8, 100.0])
GRAVEL = np.array([0.7, 4.2, 13.8, 18.2, 18.2, 18.2, 25.1, 35.8, 59.2, 98.7, 100.0])


def test_clean_sand_sets_fines_and_midpoint():
    out = clean_sand(SILTY_SAND, 5.0)
    assert is_valid(out)
    assert out[3] == pytest.approx(5.0)
    assert out[2] == pytest.approx(19.0 * 5.0 / 45.6)
    assert out[4] == pytest.approx(0.5 * (5.0 + 96.3))
    assert np.allclose(out[5:], SILTY_SAND[5:])
    with pytest.raises(ConfigurationError):
        clean_sand(SILTY_SAND, 120.0)


def test_shift_coarser_moves_the_curve_right():
    assert np.allclose(shift_coarser(GRAVEL, 1.0), GRAVEL)
    assert np.allclose(shift_coarser(GRAVEL, 0.5), GRAVEL)
    out = shift_coarser(GRAVEL, 10**0.5)  # about one support step on the log axis
    assert is_valid(out)
    assert np.allclose(out[1:-1], GRAVEL[:-2], atol=0.25)  # support steps alternate 0.4983 / 0.5017 decades
    with pytest.raises(ConfigurationError):
        shift_coarser(GRAVEL, 0.0)


def test_rules_route_by_predicted_two_mm_share():
    rules = PriorRules()
    assert rules.sand_weight(SILTY_SAND) == 1.0 and rules.sand_weight(GRAVEL) == 0.0
    sand = rules.apply(SILTY_SAND, coarse_ratio=3.0)  # sands are never shifted
    assert sand[3] == pytest.approx(5.0) and sand[8] == pytest.approx(SILTY_SAND[8])
    gravel = rules.apply(GRAVEL, coarse_ratio=3.0)
    assert gravel[8] < GRAVEL[8] and np.allclose(rules.apply(GRAVEL, 1.0), GRAVEL)
    with pytest.raises(ConfigurationError):
        PriorRules(sand_from=95, sand_full=80)

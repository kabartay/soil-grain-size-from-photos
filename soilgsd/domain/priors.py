"""Physical rules for soils outside the training range: the second final pick's post-processing.

Cross-validation cannot check these rules (no clean sands and no cobble soils in training, apart from H616), so they
are fixed in advance with physical reasons and never tuned on the leaderboard. See docs/DESIGN.md, 2026-11-25.

1. **Clean-sand rule.** At 4.5 px/mm a silt and a clean fine sand look the same, and 10 of the 11 fine training soils
   are silty, so the model gives every sand 30-45% fines. For a soil the model itself predicts to be sand-dominated,
   the rule sets the fines (finer than 0.063 mm) to the clean-sand level, scales the finer points in proportion, and
   puts 0.2 mm, the log-midpoint of 0.063 and 0.63 mm, at the mean of those two points. It is blended in with a weight
   that ramps with the predicted share passing 2 mm (:meth:`PriorRules.sand_weight`).
2. **Coarse shift.** For a gravel-dominated soil whose visible grains are coarser than in any training photo, the curve
   is shifted along the log-diameter axis by the ratio of its visible median grain size to the training maximum:
   ``F_new(x) = F(x / ratio)``. Within the training range (ratio <= 1) nothing changes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from soilgsd.domain.errors import ConfigurationError
from soilgsd.domain.grid import SIZES_MM, repair

_LOG_SIZES = np.log10(np.asarray(SIZES_MM))
_FINES = SIZES_MM.index(0.063)  # index 3
_SAND_MID = SIZES_MM.index(0.2)  # index 4, log-midpoint of 0.063 and 0.63
_MEDIUM_SAND = SIZES_MM.index(0.63)  # index 5
_TWO_MM = SIZES_MM.index(2.0)  # index 6


def shift_coarser(curve: NDArray[np.float64], ratio: float) -> NDArray[np.float64]:
    """``F_new(x) = F(x / ratio)``: the same curve moved to larger diameters, log-linear between points.

    Below 0.002 mm the curve is held at its first value. Ratios at or below 1 return the curve unchanged.

    Raises:
        ConfigurationError: a non-positive ratio.
    """
    if not ratio > 0:
        raise ConfigurationError(f"ratio must be positive, got {ratio}")
    if ratio <= 1:
        return np.array(curve, dtype=np.float64)
    return repair(np.interp(_LOG_SIZES - np.log10(ratio), _LOG_SIZES, np.asarray(curve, dtype=np.float64)))


def clean_sand(curve: NDArray[np.float64], fines: float) -> NDArray[np.float64]:
    """The curve with ``fines`` percent finer than 0.063 mm, finer points scaled in proportion, and the 0.2 mm point at
    the mean of the 0.063 and 0.63 mm points. Coarser points are kept.

    Raises:
        ConfigurationError: ``fines`` outside [0, 100].
    """
    if not 0 <= fines <= 100:
        raise ConfigurationError(f"fines must be in [0, 100], got {fines}")
    out = np.array(curve, dtype=np.float64)
    old = out[_FINES]
    scale = fines / old if old > 0 else 0.0
    out[: _FINES + 1] = np.r_[out[:_FINES] * scale, fines] if old > 0 else np.r_[np.zeros(_FINES), fines]
    out[_SAND_MID] = 0.5 * (out[_FINES] + out[_MEDIUM_SAND])
    return repair(out)


@dataclass(frozen=True)
class PriorRules:
    """Fixed parameters of the two rules (set on 2026-11-25 before any submission with them).

    Attributes:
        clean_fines: fines of a clean sand, percent (DIN EN ISO 14688-2 "clean": under 5% fines).
        sand_from: predicted percent passing 2 mm where the sand weight starts rising from 0.
        sand_full: predicted percent passing 2 mm where the sand weight reaches 1.
        gravel_below: the coarse shift applies only when the predicted percent passing 2 mm is below this.
    """

    clean_fines: float = 5.0
    sand_from: float = 80.0
    sand_full: float = 95.0
    gravel_below: float = 50.0

    def __post_init__(self) -> None:
        if not 0 <= self.clean_fines <= 100 or not 0 <= self.sand_from < self.sand_full <= 100:
            raise ConfigurationError(f"invalid prior parameters {self}")

    def sand_weight(self, curve: NDArray[np.float64]) -> float:
        """0 for soils with much gravel, 1 for clearly sand-dominated soils, linear in between."""
        return float(np.clip((curve[_TWO_MM] - self.sand_from) / (self.sand_full - self.sand_from), 0.0, 1.0))

    def apply(self, curve: NDArray[np.float64], coarse_ratio: float = 1.0) -> NDArray[np.float64]:
        """Apply both rules to one predicted curve.

        Args:
            curve: the model's (repaired) prediction.
            coarse_ratio: visible median grain size of this soil over the largest one among the training soils.
        """
        base = np.asarray(curve, dtype=np.float64)
        w = self.sand_weight(base)
        out = (1 - w) * base + w * clean_sand(base, self.clean_fines) if w > 0 else base.copy()
        if base[_TWO_MM] < self.gravel_below:
            out = shift_coarser(out, coarse_ratio)
        return repair(out)

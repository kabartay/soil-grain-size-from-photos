"""The eleven DIN EN ISO 14688-1 support points and the rules a grading curve must obey.

A grading curve is the cumulative mass fraction (percent passing) at the eleven grain diameters in
:data:`SIZES_MM`. Kaggle rejects a curve unless it is numeric, inside [0, 100], non-decreasing and exactly 100 at
200 mm. Every prediction leaves the pipeline through :func:`repair`, which projects onto that set.
"""

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from soilgsd.domain.errors import ConfigurationError

SIZES_MM: Final[tuple[float, ...]] = (0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2.0, 6.3, 20.0, 63.0, 200.0)
"""Support points in millimetres, finest first."""

COLUMNS: Final[tuple[str, ...]] = ("0.002", "0.0063", "0.02", "0.063", "0.2", "0.63", "2", "6.3", "20", "63", "200")
"""Submission header names, in the order of :data:`SIZES_MM` (``sample_submission.csv`` spelling)."""

N_POINTS: Final[int] = len(SIZES_MM)
"""Number of support points (11)."""

LOG_WIDTHS: Final[NDArray[np.float64]] = np.diff(np.log10(np.asarray(SIZES_MM)))
"""Width of each of the ten intervals on the log10 axis: the metric's weights (about 0.5 each)."""

FULL: Final[float] = 100.0
"""Percent passing at the largest support point."""


def as_curves(curves: ArrayLike) -> NDArray[np.float64]:
    """Validate and return curves as a float array of shape (n, 11).

    Args:
        curves: one curve of shape (11,) or several of shape (n, 11).

    Raises:
        ConfigurationError: the last dimension is not 11 or the array has more than two dimensions.
    """
    arr = np.atleast_2d(np.asarray(curves, dtype=np.float64))
    if arr.ndim != 2 or arr.shape[1] != N_POINTS:
        raise ConfigurationError(f"curves must have shape (n, {N_POINTS}), got {np.shape(curves)}")
    return arr


def repair(curves: ArrayLike) -> NDArray[np.float64]:
    """Project raw predictions onto valid grading curves.

    Non-finite values become 0, values are clipped to [0, 100], made non-decreasing by isotonic regression (pool
    adjacent violators, unweighted: the L2 projection onto monotone sequences), and the last point is set to 100.

    Args:
        curves: array of shape (n, 11) or (11,), percent passing.

    Returns:
        Array of the input's shape whose rows pass every Kaggle check.
    """
    arr = np.nan_to_num(as_curves(curves), nan=0.0, posinf=FULL, neginf=0.0)
    out = np.vstack([_isotonic(np.clip(row, 0.0, FULL)) for row in arr])
    out[:, -1] = FULL
    out = np.clip(out, 0.0, FULL)
    return out[0] if np.ndim(curves) == 1 else out


def _isotonic(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Pool-adjacent-violators fit of a non-decreasing sequence to ``values`` (equal weights)."""
    means: list[float] = []
    counts: list[int] = []
    for value in values:
        means.append(float(value))
        counts.append(1)
        while len(means) > 1 and means[-2] > means[-1]:
            total = means[-2] * counts[-2] + means[-1] * counts[-1]
            count = counts[-2] + counts[-1]
            means[-2:] = [total / count]
            counts[-2:] = [count]
    return np.repeat(np.asarray(means), counts)


def is_valid(curve: ArrayLike, atol: float = 1e-9) -> bool:
    """Whether one curve passes Kaggle's structural checks: finite, in [0, 100], non-decreasing, 100 at 200 mm."""
    row = np.asarray(curve, dtype=np.float64)
    return bool(
        row.shape == (N_POINTS,)
        and np.all(np.isfinite(row))
        and np.all(row >= -atol)
        and np.all(row <= FULL + atol)
        and np.all(np.diff(row) >= -atol)
        and abs(row[-1] - FULL) <= atol
    )


def to_fractions(curves: ArrayLike) -> NDArray[np.float64]:
    """Cumulative curves (n, 11) to mass percent per class (n, 11): finest class first, rows sum to the last point."""
    return np.diff(as_curves(curves), axis=1, prepend=0.0)


def from_fractions(fractions: ArrayLike) -> NDArray[np.float64]:
    """Inverse of :func:`to_fractions`. Negative fractions become 0 and each row is rescaled to sum to 100.

    A row with no mass at all becomes the uniform curve.
    """
    arr = np.clip(as_curves(fractions), 0.0, None)
    total = arr.sum(axis=1, keepdims=True)
    uniform = np.full_like(arr, FULL / N_POINTS)
    shares = np.divide(arr * FULL, total, out=uniform, where=total > 0)
    return np.cumsum(shares, axis=1)

"""The eleven DIN EN ISO 14688-1 support points and the rules a grading curve must obey.

A grading curve is the cumulative mass fraction (percent passing) at the eleven grain diameters in
:data:`SIZES_MM`. Kaggle rejects a curve unless it is numeric, inside [0, 100], non-decreasing and
exactly 100 at 200 mm. Every prediction leaves the pipeline through :func:`repair`.
"""

from __future__ import annotations

import numpy as np

SIZES_MM: tuple[float, ...] = (0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2.0, 6.3, 20.0, 63.0, 200.0)
"""Support points in millimetres, finest first."""

COLUMNS: tuple[str, ...] = ("0.002", "0.0063", "0.02", "0.063", "0.2", "0.63", "2", "6.3", "20", "63", "200")
"""Submission header names, in the order of :data:`SIZES_MM` (``sample_submission.csv`` spelling)."""

N_POINTS = len(SIZES_MM)

LOG_WIDTHS: np.ndarray = np.diff(np.log10(np.asarray(SIZES_MM)))
"""Width of each of the ten intervals on the log10 axis; the metric's weights (about 0.5 each)."""


def repair(curves: np.ndarray) -> np.ndarray:
    """Project raw predictions onto valid grading curves.

    Values are clipped to [0, 100], made non-decreasing by isotonic regression (pool adjacent
    violators, unweighted, which is the L2 projection onto monotone sequences), and the last point is
    set to 100.

    Args:
        curves: array of shape (n, 11) or (11,), percent passing.

    Returns:
        Array of the same shape whose rows satisfy every Kaggle check.
    """
    arr = np.atleast_2d(np.asarray(curves, dtype=float))
    out = np.empty_like(arr)
    for row_index, row in enumerate(arr):
        out[row_index] = _isotonic(np.clip(row, 0.0, 100.0))
    out[:, -1] = 100.0
    out = np.clip(out, 0.0, 100.0)
    return out.reshape(np.shape(curves)) if np.ndim(curves) == 1 else out


def _isotonic(values: np.ndarray) -> np.ndarray:
    """Pool-adjacent-violators fit of a non-decreasing sequence to ``values`` (equal weights)."""
    blocks: list[list[float]] = []  # each block: [mean, count]
    for value in values:
        blocks.append([float(value), 1.0])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            mean_b, n_b = blocks.pop()
            mean_a, n_a = blocks.pop()
            blocks.append([(mean_a * n_a + mean_b * n_b) / (n_a + n_b), n_a + n_b])
    return np.concatenate([np.full(int(n), mean) for mean, n in blocks])


def is_valid(curve: np.ndarray, atol: float = 1e-9) -> bool:
    """Whether one curve passes Kaggle's structural checks (range, monotone, 100 at 200 mm)."""
    row = np.asarray(curve, dtype=float)
    return bool(
        row.shape == (N_POINTS,)
        and np.all(np.isfinite(row))
        and np.all(row >= -atol)
        and np.all(row <= 100.0 + atol)
        and np.all(np.diff(row) >= -atol)
        and abs(row[-1] - 100.0) <= atol
    )


def to_fractions(curves: np.ndarray) -> np.ndarray:
    """Cumulative curves (n, 11) to mass fractions per class (n, 11): finest class first, sums to 100."""
    arr = np.atleast_2d(np.asarray(curves, dtype=float))
    return np.diff(arr, axis=1, prepend=0.0)


def from_fractions(fractions: np.ndarray) -> np.ndarray:
    """Inverse of :func:`to_fractions`; fractions are renormalised to sum to 100 first."""
    arr = np.clip(np.atleast_2d(np.asarray(fractions, dtype=float)), 0.0, None)
    total = arr.sum(axis=1, keepdims=True)
    arr = np.where(total > 0, arr / np.where(total > 0, total, 1.0) * 100.0, 100.0 / arr.shape[1])
    return np.cumsum(arr, axis=1)

"""Local copy of the competition metric (Evaluation page, formula image in ``refs/pages/emd_formula.png``).

    EMD = sum_{i=1..10} |F_i - F^_i| * (log10 x_{i+1} - log10 x_i)

The sum runs over the first ten support points (left-endpoint rule); the 200 mm point is always 100
and never enters. The score is the mean EMD over samples, in [0, 500], lower is better.
"""

from __future__ import annotations

import numpy as np

from soilgsd.domain.grid import LOG_WIDTHS, N_POINTS


def emd(truth: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Per-sample log-weighted EMD.

    Args:
        truth: true curves, shape (n, 11) or (11,), percent passing.
        pred: predicted curves, same shape.

    Returns:
        Array of shape (n,) (a 0-d array for single curves).
    """
    t = np.asarray(truth, dtype=float)
    p = np.asarray(pred, dtype=float)
    if t.shape != p.shape or t.shape[-1] != N_POINTS:
        raise ValueError(f"shape mismatch: {t.shape} vs {p.shape}")
    return np.sum(np.abs(t[..., :-1] - p[..., :-1]) * LOG_WIDTHS, axis=-1)


def mean_emd(truth: np.ndarray, pred: np.ndarray) -> float:
    """Competition score: mean of :func:`emd` over samples."""
    return float(np.mean(emd(np.atleast_2d(truth), np.atleast_2d(pred))))


def pointwise_median(curves: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Weighted per-point median of curves (n, 11).

    The metric is a weighted L1 per point, so the per-point median minimises the mean EMD of a constant
    prediction. The per-point median of non-decreasing curves is itself non-decreasing.
    """
    arr = np.atleast_2d(np.asarray(curves, dtype=float))
    w = np.ones(len(arr)) if weights is None else np.asarray(weights, dtype=float)
    out = np.empty(arr.shape[1])
    for j in range(arr.shape[1]):
        order = np.argsort(arr[:, j], kind="stable")
        cum = np.cumsum(w[order])
        k = int(np.searchsorted(cum, 0.5 * cum[-1]))
        out[j] = arr[order[k], j]
    return out

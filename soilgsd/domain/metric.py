"""Local copy of the competition metric (Evaluation page; formula image saved as ``refs/pages/emd_formula.png``).

    EMD = sum_{i=1..10} |F_i - F^_i| * (log10 x_{i+1} - log10 x_i)

The sum runs over the first ten support points (left-endpoint rule); the 200 mm point is always 100 and never
enters. The competition score is the mean EMD over samples, in [0, 500]; lower is better. Because the metric is a
weighted absolute error per point, the per-point (weighted) median is the best constant prediction.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from soilgsd.domain.errors import ConfigurationError
from soilgsd.domain.grid import LOG_WIDTHS, as_curves


def emd(truth: ArrayLike, pred: ArrayLike) -> NDArray[np.float64]:
    """Per-sample log-weighted EMD.

    Args:
        truth: true curves, shape (n, 11) or (11,), percent passing.
        pred: predicted curves, same shape.

    Returns:
        Array of shape (n,); a 0-d array for single curves.

    Raises:
        ConfigurationError: the shapes differ or are not (n, 11).
    """
    if np.shape(truth) != np.shape(pred):
        raise ConfigurationError(f"shape mismatch: {np.shape(truth)} vs {np.shape(pred)}")
    t, p = as_curves(truth), as_curves(pred)
    scores = np.sum(np.abs(t[:, :-1] - p[:, :-1]) * LOG_WIDTHS, axis=1)
    return scores[0] if np.ndim(truth) == 1 else scores


def mean_emd(truth: ArrayLike, pred: ArrayLike) -> float:
    """Competition score: mean of :func:`emd` over samples."""
    return float(np.mean(emd(as_curves(truth), as_curves(pred))))


def pointwise_median(curves: ArrayLike, weights: ArrayLike | None = None) -> NDArray[np.float64]:
    """Weighted per-point median of curves (n, 11), taking the lower median on ties.

    The per-point median of non-decreasing curves is itself non-decreasing, so the result is a valid curve whenever
    the inputs are.

    Raises:
        ConfigurationError: the weights do not match the curves, are negative, or sum to zero.
    """
    arr = as_curves(curves)
    w = np.ones(len(arr)) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (len(arr),) or np.any(w < 0) or not w.sum() > 0:
        raise ConfigurationError(f"weights must be {len(arr)} non-negative values with a positive sum")
    out = np.empty(arr.shape[1])
    for j in range(arr.shape[1]):
        order = np.argsort(arr[:, j], kind="stable")
        cumulative = np.cumsum(w[order])
        out[j] = arr[order[int(np.searchsorted(cumulative, 0.5 * cumulative[-1]))], j]
    return out

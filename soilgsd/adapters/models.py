"""Curve models (:class:`~soilgsd.application.ports.CurveModel` implementations) for 24 training soils.

With so few soils the models stay small: a constant, nearest neighbours, and a ridge regression onto the
leading principal components of logit-transformed curves (91% of curve variance is one component).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from soilgsd.domain.metric import pointwise_median

_EPS = 0.005


def _logit(curves: np.ndarray, eps: float) -> np.ndarray:
    """Logit of the first ten points as fractions, clipped to [eps, 1 - eps]."""
    p = np.clip(np.asarray(curves)[:, :-1] / 100.0, eps, 1 - eps)
    return np.log(p / (1 - p))


def _expit(z: np.ndarray) -> np.ndarray:
    """Inverse of :func:`_logit`, with the 200 mm point (100) appended."""
    p = 100.0 / (1.0 + np.exp(-z))
    return np.hstack([p, np.full((len(p), 1), 100.0)])


@dataclass
class MedianCurve:
    """Ignores the photos: predicts the per-point median of the training curves (the EMD-optimal constant)."""

    curve_: np.ndarray | None = None

    @property
    def name(self) -> str:
        return "median"

    def fit(self, features: np.ndarray, curves: np.ndarray) -> MedianCurve:
        self.curve_ = pointwise_median(curves)
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        return np.tile(self.curve_, (len(features), 1))


@dataclass
class KnnMedian:
    """Per-point median of the curves of the ``k`` nearest training rows in standardised feature space."""

    k: int = 5
    scaler_: StandardScaler = field(default_factory=StandardScaler)
    x_: np.ndarray | None = None
    y_: np.ndarray | None = None

    @property
    def name(self) -> str:
        return f"knn_median_k{self.k}"

    def fit(self, features: np.ndarray, curves: np.ndarray) -> KnnMedian:
        self.x_ = self.scaler_.fit_transform(features)
        self.y_ = np.asarray(curves, dtype=float)
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        x = self.scaler_.transform(features)
        d = ((x[:, None, :] - self.x_[None, :, :]) ** 2).sum(axis=2)
        k = min(self.k, len(self.x_))
        return np.array([pointwise_median(self.y_[np.argsort(row)[:k]]) for row in d])


@dataclass
class RidgeLogitPca:
    """Standardised features -> ridge -> scores of the first ``n_components`` PCs of the logit curves.

    Attributes:
        alpha: ridge penalty (on standardised features).
        n_components: PCs of the logit curve kept as targets.
        eps: logit clipping, as a fraction.
    """

    alpha: float = 10.0
    n_components: int = 3
    eps: float = _EPS
    scaler_: StandardScaler = field(default_factory=StandardScaler)
    pca_: PCA | None = None
    ridge_: Ridge | None = None

    @property
    def name(self) -> str:
        return f"ridge_logitpca_a{self.alpha:g}_k{self.n_components}"

    def fit(self, features: np.ndarray, curves: np.ndarray) -> RidgeLogitPca:
        z = _logit(curves, self.eps)
        self.pca_ = PCA(n_components=min(self.n_components, len(z) - 1, z.shape[1])).fit(z)
        self.ridge_ = Ridge(alpha=self.alpha).fit(self.scaler_.fit_transform(features), self.pca_.transform(z))
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        scores = self.ridge_.predict(self.scaler_.transform(features))
        return _expit(self.pca_.inverse_transform(np.atleast_2d(scores)))


@dataclass
class Blend:
    """Weighted mean of member models' curves (EMD is linear in the curve, so a mean of valid curves is valid)."""

    members: list = field(default_factory=list)
    weights: tuple[float, ...] = ()

    @property
    def name(self) -> str:
        return "blend(" + ",".join(m.name for m in self.members) + ")"

    def fit(self, features: np.ndarray, curves: np.ndarray) -> Blend:
        for m in self.members:
            m.fit(features, curves)
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        w = np.asarray(self.weights or [1.0] * len(self.members), dtype=float)
        preds = np.stack([m.predict(features) for m in self.members])
        return np.tensordot(w / w.sum(), preds, axes=1)

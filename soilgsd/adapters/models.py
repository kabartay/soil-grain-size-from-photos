"""Curve models (:class:`~soilgsd.application.ports.CurveModel` implementations) for 24 training soils.

With so few soils the models stay small: a constant, nearest neighbours, and a ridge regression onto the leading
principal components of logit-transformed curves (91% of curve variance is one component), plus a blend.

:class:`BaseCurveModel` holds the shared contract: it validates inputs, tracks whether the model is fitted, and checks
output shapes, so subclasses implement only ``_fit`` and ``_predict``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Self

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from soilgsd.application.ports import CurveModel, FloatArray
from soilgsd.domain.errors import ConfigurationError, NotFittedError
from soilgsd.domain.grid import FULL, N_POINTS, as_curves
from soilgsd.domain.metric import pointwise_median


def _logit(curves: FloatArray, eps: float) -> FloatArray:
    """Logit of the first ten points as fractions, clipped to [eps, 1 - eps]."""
    p = np.clip(curves[:, :-1] / FULL, eps, 1 - eps)
    return np.log(p / (1 - p))


def _expit(z: FloatArray) -> FloatArray:
    """Inverse of :func:`_logit`, with the 200 mm point (100) appended."""
    p = FULL / (1.0 + np.exp(-z))
    return np.hstack([p, np.full((len(p), 1), FULL)])


class BaseCurveModel(ABC):
    """Template for curve models: input validation, fitted-state tracking and output checks."""

    def __init__(self) -> None:
        self._n_features: int | None = None

    @property
    @abstractmethod
    def name(self) -> str:
        """Description including hyper-parameters."""

    @property
    def fitted(self) -> bool:
        """Whether :meth:`fit` has run."""
        return self._n_features is not None

    def fit(self, features: FloatArray, curves: FloatArray) -> Self:
        """Fit on (n, d) finite features and (n, 11) curves.

        Raises:
            ConfigurationError: shapes disagree, inputs are not finite, or there are no rows.
        """
        x = self._check_features(features)
        y = as_curves(curves)
        if len(x) != len(y) or not len(x):
            raise ConfigurationError(f"{len(x)} feature rows for {len(y)} curves")
        if not np.all(np.isfinite(y)):
            raise ConfigurationError("curves contain non-finite values")
        self._fit(x, y)
        self._n_features = x.shape[1]
        return self

    def predict(self, features: FloatArray) -> FloatArray:
        """Raw (n, 11) predictions; not necessarily valid curves.

        Raises:
            NotFittedError: called before :meth:`fit`.
            ConfigurationError: the feature width differs from the one seen in :meth:`fit`.
        """
        if self._n_features is None:
            raise NotFittedError(f"{self.name} must be fitted before predict")
        x = self._check_features(features)
        if x.shape[1] != self._n_features:
            raise ConfigurationError(f"{self.name} was fitted on {self._n_features} features, got {x.shape[1]}")
        out = np.asarray(self._predict(x), dtype=np.float64)
        if out.shape != (len(x), N_POINTS):
            raise AssertionError(f"{self.name} returned shape {out.shape}")
        return out

    @staticmethod
    def _check_features(features: FloatArray) -> FloatArray:
        x = np.atleast_2d(np.asarray(features, dtype=np.float64))
        if x.ndim != 2 or not np.all(np.isfinite(x)):
            raise ConfigurationError("features must be a finite 2-D array")
        return x

    @abstractmethod
    def _fit(self, x: FloatArray, y: FloatArray) -> None:
        """Fit on validated inputs."""

    @abstractmethod
    def _predict(self, x: FloatArray) -> FloatArray:
        """Predict (n, 11) from validated inputs."""


class MedianCurve(BaseCurveModel):
    """Ignores the photos: predicts the per-point median of the training curves (the EMD-optimal constant)."""

    def __init__(self) -> None:
        super().__init__()
        self._curve: FloatArray = np.zeros(N_POINTS)

    @property
    def name(self) -> str:
        return "median"

    def _fit(self, x: FloatArray, y: FloatArray) -> None:
        self._curve = pointwise_median(y)

    def _predict(self, x: FloatArray) -> FloatArray:
        return np.tile(self._curve, (len(x), 1))


class KnnMedian(BaseCurveModel):
    """Per-point median of the curves of the ``k`` nearest training rows in standardised feature space.

    Args:
        k: number of neighbours (capped at the training size).
    """

    def __init__(self, k: int = 5) -> None:
        super().__init__()
        if int(k) < 1:
            raise ConfigurationError(f"k must be >= 1, got {k}")
        self.k = int(k)
        self._scaler = StandardScaler()
        self._x: FloatArray = np.empty((0, 0))
        self._y: FloatArray = np.empty((0, N_POINTS))

    @property
    def name(self) -> str:
        return f"knn_median_k{self.k}"

    def _fit(self, x: FloatArray, y: FloatArray) -> None:
        self._x = self._scaler.fit_transform(x)
        self._y = y

    def _predict(self, x: FloatArray) -> FloatArray:
        z = self._scaler.transform(x)
        distances = ((z[:, None, :] - self._x[None, :, :]) ** 2).sum(axis=2)
        k = min(self.k, len(self._x))
        return np.array([pointwise_median(self._y[np.argsort(row, kind="stable")[:k]]) for row in distances])


class RidgeLogitPca(BaseCurveModel):
    """Standardised features -> ridge -> scores of the first ``n_components`` PCs of the logit curves.

    Args:
        alpha: ridge penalty on standardised features.
        n_components: principal components of the logit curve used as targets (capped by the data).
        eps: logit clipping, as a fraction.
    """

    def __init__(self, alpha: float = 10.0, n_components: int = 3, eps: float = 0.005) -> None:
        super().__init__()
        if alpha < 0 or int(n_components) < 1 or not 0 < eps < 0.5:
            raise ConfigurationError(f"invalid ridge parameters alpha={alpha}, n_components={n_components}, eps={eps}")
        self.alpha, self.n_components, self.eps = float(alpha), int(n_components), float(eps)
        self._scaler = StandardScaler()
        self._pca = PCA()
        self._ridge = Ridge()

    @property
    def name(self) -> str:
        return f"ridge_logitpca_a{self.alpha:g}_k{self.n_components}"

    def _fit(self, x: FloatArray, y: FloatArray) -> None:
        z = _logit(y, self.eps)
        self._pca = PCA(n_components=min(self.n_components, len(z) - 1, z.shape[1]) or 1).fit(z)
        self._ridge = Ridge(alpha=self.alpha).fit(self._scaler.fit_transform(x), self._pca.transform(z))

    def _predict(self, x: FloatArray) -> FloatArray:
        scores = np.atleast_2d(self._ridge.predict(self._scaler.transform(x)))
        return _expit(self._pca.inverse_transform(scores))


class Blend(BaseCurveModel):
    """Weighted mean of member models' curves. The metric is linear in the curve, and a mean of valid curves is valid.

    Args:
        members: models to fit on the same data.
        weights: one non-negative weight per member (default equal); normalised to sum to one.
    """

    def __init__(self, members: Sequence[CurveModel], weights: Sequence[float] | None = None) -> None:
        super().__init__()
        if not members:
            raise ConfigurationError("a blend needs at least one member")
        w = np.ones(len(members)) if weights is None else np.asarray(weights, dtype=np.float64)
        if w.shape != (len(members),) or np.any(w < 0) or not w.sum() > 0:
            raise ConfigurationError(f"blend weights {weights} do not fit {len(members)} members")
        self.members = list(members)
        self.weights = w / w.sum()

    @property
    def name(self) -> str:
        return "blend(" + ",".join(m.name for m in self.members) + ")"

    def _fit(self, x: FloatArray, y: FloatArray) -> None:
        for member in self.members:
            member.fit(x, y)

    def _predict(self, x: FloatArray) -> FloatArray:
        return np.tensordot(self.weights, np.stack([m.predict(x) for m in self.members]), axes=1)


ModelBuilder = Callable[..., CurveModel]
"""Constructor taking keyword hyper-parameters and returning an unfitted model."""


def ridge_knn_blend(alpha: float = 30.0, n_components: int = 3, k: int = 5) -> Blend:
    """Equal blend of :class:`RidgeLogitPca` and :class:`KnnMedian` (the v1 submission model)."""
    return Blend([RidgeLogitPca(alpha=alpha, n_components=n_components), KnnMedian(k=k)])

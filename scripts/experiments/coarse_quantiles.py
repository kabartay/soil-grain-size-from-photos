"""Do visible-grain size quantiles (from the bright pattern spectrum) track the coarse support points?

Prints, per training soil, the visible d50/d84 (mm) and the label at 2, 6.3, 20 mm, the Spearman correlation of each
quantile with logit(percent passing) at each coarse point, and the same quantiles for the test soils.
Run: .venv/bin/python scripts/experiments/coarse_quantiles.py
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from soilgsd.adapters.feature_cache import FeatureCache
from soilgsd.adapters.files import KaggleFiles
from soilgsd.adapters.granulometry import GranulometryFeatures
from soilgsd.application.predict import sample_means

SIZES = (2.0, 3.5, 6.3, 11.0, 20.0, 35.0, 63.0)


def visible_quantile(log_spectrum: np.ndarray, q: float) -> float:
    """Size (mm) below which a share ``q`` of the bright spectrum's volume lies, log-interpolated."""
    mass = np.exp(log_spectrum[: len(SIZES)])
    cumulative = np.cumsum(mass) / mass.sum()
    return float(10 ** np.interp(q, cumulative, np.log10(SIZES)))


def main() -> None:
    dataset = KaggleFiles().load()
    table = FeatureCache(GranulometryFeatures(sizes_mm=SIZES, flatten_mm=40.0), workers=4).features(dataset.photos)
    x_train, ids = sample_means(table, dataset.train_ids)
    y = dataset.curves_of(ids)
    q50 = np.array([visible_quantile(r, 0.5) for r in x_train])
    q84 = np.array([visible_quantile(r, 0.84) for r in x_train])
    print("soil    d50vis d84vis  F(2) F(6.3) F(20)")
    for sid, a, b, row in sorted(zip(ids, q50, q84, y, strict=True), key=lambda t: t[1]):
        print(f"{sid:6} {a:6.1f} {b:6.1f} {row[6]:5.1f} {row[7]:6.1f} {row[8]:5.1f}")
    for column, size in ((6, 2.0), (7, 6.3), (8, 20.0)):
        r50 = spearmanr(q50, y[:, column]).statistic
        r84 = spearmanr(q84, y[:, column]).statistic
        print(f"Spearman with F({size:g} mm): d50vis {r50:+.2f}, d84vis {r84:+.2f}")
    x_test, test_ids = sample_means(table, dataset.test_ids)
    print("test soils:")
    for sid, row in zip(test_ids, x_test, strict=True):
        print(f"  {sid:28} d50vis {visible_quantile(row, 0.5):5.1f}  d84vis {visible_quantile(row, 0.84):5.1f}")


if __name__ == "__main__":
    main()

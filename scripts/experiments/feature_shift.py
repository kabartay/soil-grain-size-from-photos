"""How far do test photos sit from training photos, feature by feature?

For each extractor, prints the median over features of |mean(test) - mean(train)| / sd(train) (photo level), the
largest shifts, and the finest-scale DoG energy (sharpness) per camera. A pipeline difference between the
host-downsampled training photos and our downsampled test photos shows up as a large, systematic shift.
Run: .venv/bin/python scripts/experiments/feature_shift.py
"""

from __future__ import annotations

import numpy as np

from soilgsd.adapters.feature_cache import FeatureCache
from soilgsd.adapters.files import KaggleFiles
from soilgsd.interfaces.cli import FEATURES


def main() -> None:
    dataset = KaggleFiles().load()
    train = [i for i, p in enumerate(dataset.photos) if p.sample_id in dataset.train_ids]
    test = [i for i, p in enumerate(dataset.photos) if p.sample_id in dataset.test_ids]
    for name in ("texture", "texture-q75", "granulometry-coarse"):
        values = FeatureCache(FEATURES[name](), workers=4).features(dataset.photos).values
        mu, sd = values[train].mean(axis=0), values[train].std(axis=0) + 1e-9
        shift = (values[test].mean(axis=0) - mu) / sd
        top = np.argsort(-np.abs(shift))[:5]
        print(
            f"{name:20} median |shift| {np.median(np.abs(shift)):.2f} sd; largest: "
            + ", ".join(f"f{j} {shift[j]:+.1f}" for j in top)
        )
        if name.startswith("texture"):
            by_camera: dict[str, list[float]] = {}
            for i, p in enumerate(dataset.photos):
                by_camera.setdefault(p.camera.name, []).append(float(values[i, 0]))
            print(
                "   finest DoG log-energy by camera: "
                + ", ".join(f"{c} {np.mean(v):+.2f}" for c, v in sorted(by_camera.items()))
            )


if __name__ == "__main__":
    main()

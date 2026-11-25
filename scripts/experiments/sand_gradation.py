"""Can the full-resolution photos measure the sand gradation (0.25-2 mm) of the test soils?

For each full-resolution photo (all test photos, plus H374's as the only labelled check), at a common high scale:
remove relief and shading with a Gaussian high-pass (sigma 3 mm), then take the bright pattern spectrum (grey
openings with squares of side d). The cumulative share removed by size d, relative to the share removed by 2 mm,
estimates the fraction of the sand-size material finer than d.

Self-consistency checks printed:
  - resolution: the same relative shares at 12.4 and 8.0 px/mm (a physical measurement must not depend on pixels);
  - repeatability: spread over the photos of one soil;
  - implied curve: F(0.25), F(0.63) = fines + (F(2) - fines) * share, with fines 5% and F(2) from v2, next to v2.
Run: .venv/bin/python scripts/experiments/sand_gradation.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage

from soilgsd.adapters.files import KaggleFiles, read_curves
from soilgsd.adapters.images import PhotoScaler, ScaleSpec
from soilgsd.adapters.texture import standardised_grey

SIZES_MM = (0.25, 0.4, 0.63, 1.0, 1.6, 2.0)
SCALES = (12.4, 8.0)
FLATTEN_MM = 3.0


def relative_shares(photo, ppm: float) -> np.ndarray:  # type: ignore[no-untyped-def]
    """Cumulative bright-opening share at each size, divided by the share at 2 mm."""
    grey = standardised_grey(PhotoScaler(ScaleSpec(target_ppm=ppm, crop=0.6)).load(photo))
    detail = grey - ndimage.gaussian_filter(grey, FLATTEN_MM * ppm)
    base = detail - detail.min()
    total = float(base.mean())
    shares = []
    for size in SIZES_MM:
        side = max(2, round(size * ppm))
        shares.append(float((base - ndimage.grey_opening(base, size=(side, side))).mean()) / total)
    cumulative = np.maximum.accumulate(np.asarray(shares))
    return cumulative / cumulative[-1]


def main() -> None:
    dataset = KaggleFiles().load()
    v2_ids, v2 = read_curves(Path("submissions/v2_v1_priors.csv"))
    v2_of = dict(zip(v2_ids, v2, strict=True))
    targets = [*dataset.test_ids, "H374"]
    header = " ".join(f"{s:>5}" for s in SIZES_MM)
    print(f"relative share finer than d (mm: {header}); per soil: mean at {SCALES[0]} px/mm, then {SCALES[1]} px/mm")
    for sid in targets:
        photos = dataset.photos_of(sid)
        hi = np.array([relative_shares(p, SCALES[0]) for p in photos])
        lo = np.array([relative_shares(p, SCALES[1]) for p in photos])
        print(f"{sid[:26]:26} hi " + " ".join(f"{v:5.2f}" for v in hi.mean(0))
              + f"   photo sd {hi.std(0)[:3].mean():.2f}")  # fmt: skip
        print(f"{'':26} lo " + " ".join(f"{v:5.2f}" for v in lo.mean(0)))
        ref = v2_of.get(sid) if sid in v2_of else dataset.curve_of(sid)
        fines, f2 = 5.0, float(ref[6])
        if sid == "H374":
            fines = float(ref[3])
        f025 = fines + (f2 - fines) * hi.mean(0)[0]
        f063 = fines + (f2 - fines) * hi.mean(0)[2]
        label = "label" if sid == "H374" else "v2"
        implied = f"implied F(0.25)~{f025:5.1f} F(0.63)~{f063:5.1f}"
        print(f"{'':26} {implied} | {label}: F(0.2) {ref[4]:5.1f} F(0.63) {ref[5]:5.1f}")


if __name__ == "__main__":
    main()

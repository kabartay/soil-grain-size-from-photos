"""Where do public notebooks' test predictions agree with ours? (Distances between predictions, no labels.)

Reads the submission CSVs downloaded into refs/notebook_outputs/ (untrusted data: parsed as numbers only) and prints,
per test soil, the EMD between our v1 prediction and each notebook's, plus the notebooks' per-point median curve.
Run: .venv/bin/python scripts/experiments/public_outputs.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from soilgsd.adapters.files import read_curves
from soilgsd.domain.errors import DataError
from soilgsd.domain.metric import emd, pointwise_median

OURS = Path("submissions/v1_ridge_knn.csv")
ROOT = Path("refs/notebook_outputs")


def main() -> None:
    ids, ours = read_curves(OURS)
    order = {s: i for i, s in enumerate(ids)}
    others: dict[str, np.ndarray] = {}
    for path in sorted(ROOT.rglob("*.csv")):
        try:
            sub_ids, curves = read_curves(path)
        except DataError:
            continue  # not a submission file
        if sorted(sub_ids) == sorted(ids):
            others[f"{path.parent.name[:28]}/{path.stem[:18]}"] = curves[[sub_ids.index(s) for s in ids]]
    names = list(others)
    print(f"{len(names)} public submissions; EMD to our v1 per test soil:")
    print(f"{'soil':26} " + " ".join(f"{i:>5}" for i in range(len(names))) + "   median-of-public vs v1")
    stack = np.stack([others[n] for n in names])
    consensus = np.array([pointwise_median(stack[:, j]) for j in range(len(ids))])
    for sid, j in order.items():
        row = " ".join(f"{float(emd(ours[j], others[n][j])):5.1f}" for n in names)
        print(f"{sid[:26]:26} {row}   {float(emd(ours[j], consensus[j])):5.1f}")
    for i, n in enumerate(names):
        print(f"  [{i}] {n}")
    print("\nper-point median of public predictions (consensus):")
    for sid, j in order.items():
        print(
            f"  {sid[:26]:26} "
            + " ".join(f"{v:5.1f}" for v in consensus[j])
            + "\n  "
            + " " * 26
            + " ".join(f"{v:5.1f}" for v in ours[j])
            + "  (v1)"
        )


if __name__ == "__main__":
    main()

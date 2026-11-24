"""Writes and checks submission CSVs with the rules on the Evaluation and Data pages."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from soilgsd.domain.grid import COLUMNS, is_valid


def write_submission(path: Path, sample_ids: Sequence[str], curves: np.ndarray) -> None:
    """Write ``sample_id`` plus the eleven columns, four decimals, rows in ``sample_ids`` order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", *COLUMNS])
        for sid, curve in zip(sample_ids, curves, strict=True):
            writer.writerow([sid, *(f"{v:.4f}" for v in curve)])


def check_submission(path: Path, expected_ids: Sequence[str]) -> list[str]:
    """Problems Kaggle would reject the file for; an empty list means the file is valid.

    Checks: exact header, one row per expected id with no extras or duplicates, numeric values in
    [0, 100], non-decreasing rows, and exactly 100 at 200 mm (checked on the written text).
    """
    problems: list[str] = []
    with path.open(newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        rows = list(reader)
    if header != ["sample_id", *COLUMNS]:
        problems.append(f"header {header} != {['sample_id', *COLUMNS]}")
        return problems
    ids = [r[0] for r in rows]
    if sorted(ids) != sorted(expected_ids) or len(set(ids)) != len(ids):
        problems.append(
            f"ids differ: missing {sorted(set(expected_ids) - set(ids))}, extra {sorted(set(ids) - set(expected_ids))}"
        )
    for row in rows:
        try:
            values = np.array([float(v) for v in row[1:]])
        except ValueError:
            problems.append(f"{row[0]}: non-numeric value")
            continue
        if not is_valid(values, atol=0.0) or float(row[-1]) != 100.0:
            problems.append(f"{row[0]}: invalid curve {row[1:]}")
    return problems

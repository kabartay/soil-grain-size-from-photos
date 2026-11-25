"""Writes and checks submission CSVs against the rules on the Evaluation and Data pages.

A valid file has the exact header ``sample_id,0.002,...,200``, one row per expected id (no extras, no duplicates),
numeric values in [0, 100], non-decreasing rows, and exactly 100 in the 200 mm column. The checks run on the written
text, so rounding cannot hide a violation.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from soilgsd.adapters.images import atomic_write_bytes
from soilgsd.application.ports import FloatArray
from soilgsd.domain.errors import ConfigurationError, DataError
from soilgsd.domain.grid import COLUMNS, FULL, as_curves, is_valid

HEADER = ("sample_id", *COLUMNS)
DECIMALS = 4


def write_submission(path: Path, sample_ids: Sequence[str], curves: FloatArray) -> None:
    """Write one row per id, in ``sample_ids`` order, with :data:`DECIMALS` decimals (atomically).

    Raises:
        ConfigurationError: ids and curves differ in number, or ids repeat.
    """
    arr = as_curves(curves)
    if len(arr) != len(sample_ids) or len(set(sample_ids)) != len(sample_ids):
        raise ConfigurationError(f"{len(sample_ids)} ids (unique: {len(set(sample_ids))}) for {len(arr)} curves")
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(HEADER)
    for sid, curve in zip(sample_ids, arr, strict=True):
        writer.writerow([sid, *(f"{v:.{DECIMALS}f}" for v in curve)])
    atomic_write_bytes(path, buffer.getvalue().encode())


def check_submission(path: Path, expected_ids: Sequence[str]) -> list[str]:
    """Problems Kaggle would reject the file for; an empty list means the file is valid.

    Raises:
        DataError: the file cannot be read.
    """
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            header = next(reader, [])
            rows = list(reader)
    except OSError as exc:
        raise DataError(f"cannot read submission {path}: {exc}") from exc
    if tuple(header) != HEADER:
        return [f"header {header} != {list(HEADER)}"]
    problems: list[str] = []
    ids = [r[0] for r in rows if r]
    missing, extra = sorted(set(expected_ids) - set(ids)), sorted(set(ids) - set(expected_ids))
    if missing or extra or len(set(ids)) != len(ids):
        problems.append(f"ids differ: missing {missing}, extra {extra}, duplicates {len(ids) - len(set(ids))}")
    for number, row in enumerate(rows, start=2):
        if len(row) != len(HEADER):
            problems.append(f"line {number}: {len(row)} fields, expected {len(HEADER)}")
            continue
        try:
            values = np.array([float(v) for v in row[1:]])
        except ValueError:
            problems.append(f"line {number} ({row[0]}): non-numeric value")
            continue
        if not is_valid(values, atol=0.0) or float(row[-1]) != FULL:
            problems.append(f"line {number} ({row[0]}): invalid curve {row[1:]}")
    return problems

"""Every CLI command, end to end, on a small synthetic competition download (no real data needed).

The fake download mirrors the real layout and naming (docs/DATA.md): six training soils on two cameras at about the
common scale, and two test soils on an iPhone at twice that scale, which the pipeline downsamples as for the real test
photos. Photos are random blobs whose size grows with the soil's coarseness, so features vary between soils. The test
runs in a temporary working directory, so the relative defaults (data/raw, data/cache, runs, submissions) all point
inside it.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from soilgsd.domain.grid import COLUMNS, SIZES_MM
from soilgsd.interfaces.cli import main

TRAIN = ["H100", "H200", "H300", "H400", "H500", "H600"]  # id gaps of 100: six site groups
TEST = ["HPC_Alpha 1-1", "HPC_Beta 2-2"]


def _blobs(path: Path, size: tuple[int, int], blob_px: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    img = np.full((size[1], size[0]), 90, dtype=np.uint8)
    for _ in range(size[0] * size[1] // (blob_px * blob_px * 3)):
        r, c = rng.integers(0, size[1]), rng.integers(0, size[0])
        img[r : r + blob_px, c : c + blob_px] = rng.integers(120, 255)
    Image.fromarray(np.stack([img] * 3, axis=2)).save(path, quality=90)


def _curve(d50_log: float) -> list[float]:
    values = 100 / (1 + np.exp(-(np.log10(SIZES_MM) - d50_log) * 2.0))
    values[-1] = 100.0
    return [round(float(v), 4) for v in values]


@pytest.fixture
def fake_download(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw = tmp_path / "data/raw"
    train_dir = raw / "Training-All_Photos_updated/Training-All_Photos_updated"
    test_dir = raw / "Test_All_Photos/Test_All_Photos"
    train_dir.mkdir(parents=True)
    test_dir.mkdir(parents=True)
    (raw / "ppm_updated.csv").write_text(
        "phone,camera,width,height,ppm\n"  # small native sizes keep every photo near 4.5 px/mm: fast
        "iPhone 16,iPhone 16,571,428,9.0\n"
        "Motorola Edge,motorola edge 20,800,360,9.2\n"
        "Samsung A52,SM-A525F,800,600,9.1\n"
    )
    with (raw / "Training_labels_updated.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", *COLUMNS])
        for i, sid in enumerate(TRAIN):
            writer.writerow([sid, *_curve(-1.5 + 0.5 * i)])
    with (raw / "sample_submission.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", *COLUMNS])
        for sid in TEST:
            writer.writerow([sid, *([0.0] * 11)])
    for i, sid in enumerate(TRAIN):
        for n in (1, 2):
            _blobs(train_dir / f"Motorola_Edge_{sid}_0{n}.jpg", (400, 180), 2 + i, seed=10 * i + n)
            _blobs(train_dir / f"Samsung_A52_{sid}_0{n}.jpg", (400, 300), 2 + i, seed=100 + 10 * i + n)
    for i, sid in enumerate(TEST):
        _blobs(test_dir / f"iPhone16_{sid} (1).JPG", (571, 428), 3 + 2 * i, seed=500 + i)
    return tmp_path


def _run(*argv: str) -> int:
    with pytest.raises(SystemExit) as exc:
        main(list(argv))
    return int(exc.value.code or 0)


def test_every_command(fake_download, capsys):
    assert _run("inventory") == 0
    assert "train samples 6, test samples 2" in capsys.readouterr().out

    assert _run("features", "--workers", "1") == 0
    assert _run(
        "evaluate", "--model", "ridge+knn", "--param", "alpha=30", "--param", "k=2",
        "--schemes", "loso", "site", "camera", "--name", "a", "--workers", "1",
    ) == 0  # fmt: skip
    assert _run(
        "evaluate", "--model", "median", "--schemes", "loso", "site", "--name", "b", "--workers", "1"
    ) == 0  # fmt: skip
    record = json.loads(Path("runs/a.json").read_text())
    assert set(record["schemes"]) == {"loso", "site", "camera"} and record["params"] == {"alpha": 30, "k": 2}

    assert _run("compare", "runs/b.json", "runs/a.json") == 0
    assert "adopt:" in capsys.readouterr().out
    assert _run("blend-runs", "runs/a.json", "runs/b.json", "--weights", "2", "1", "--name", "ab") == 0
    assert Path("runs/ab.json").exists()

    assert _run(
        "predict", "--model", "ridge+knn", "--param", "alpha=30", "--param", "k=2",
        "--out", "submissions/v1.csv", "--workers", "1",
    ) == 0  # fmt: skip
    assert _run("apply-priors", "submissions/v1.csv", "--out", "submissions/v2.csv", "--workers", "1") == 0
    assert _run("blend-submissions", "submissions/v1.csv", "submissions/v2.csv", "--out", "submissions/mix.csv") == 0
    for name in ("v1", "v2", "mix"):
        assert _run("check-submission", f"submissions/{name}.csv") == 0


def test_errors_exit_2_and_rejections_exit_1(fake_download, capsys):
    assert _run("predict", "--model", "knn", "--param", "alpha=1", "--workers", "1") == 2
    assert "ConfigurationError" in capsys.readouterr().err
    bad = Path("submissions/bad.csv")
    bad.parent.mkdir(exist_ok=True)
    bad.write_text("sample_id," + ",".join(COLUMNS) + "\n" + f"{TEST[0]}," + ",".join(["50"] * 11) + "\n")
    assert _run("check-submission", str(bad)) == 1  # missing id, and 50 at 200 mm

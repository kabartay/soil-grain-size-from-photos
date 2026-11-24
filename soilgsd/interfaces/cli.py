"""Command-line interface: the only place where adapters are wired to the application layer.

Run ``.venv/bin/python -m soilgsd <command> --help`` for each command's options.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from soilgsd.adapters.feature_cache import photo_features
from soilgsd.adapters.files import KaggleFiles
from soilgsd.adapters.images import ScaleSpec, open_photo
from soilgsd.adapters.models import Blend, KnnMedian, MedianCurve, RidgeLogitPca
from soilgsd.adapters.submission import check_submission, write_submission
from soilgsd.adapters.texture import TextureFeatures
from soilgsd.application.ports import CurveModel, Dataset, FeatureExtractor, PhotoFeatures
from soilgsd.application.predict import FitOptions, fit_model, predict_samples
from soilgsd.application.validation import SCHEMES, compare, cross_validate
from soilgsd.domain.samples import site_groups

FEATURES: dict[str, Callable[[], FeatureExtractor]] = {
    "texture": TextureFeatures,
    "texture-colour": lambda: TextureFeatures(with_colour=True),
    "texture-q75": lambda: TextureFeatures(spec=ScaleSpec(degrade_quality=75)),
}
"""Named feature extractors; add new ones here."""

MODELS: dict[str, Callable[..., CurveModel]] = {
    "median": MedianCurve,
    "knn": KnnMedian,
    "ridge": RidgeLogitPca,
    "ridge+knn": lambda **kw: Blend([RidgeLogitPca(**kw), KnnMedian()]),
}
"""Named model constructors; keyword parameters come from ``--param name=value``."""

RUNS = Path("runs")


def _params(pairs: list[str]) -> dict[str, float | int]:
    out: dict[str, float | int] = {}
    for pair in pairs:
        key, value = pair.split("=", 1)
        out[key] = int(value) if value.lstrip("-").isdigit() else float(value)
    return out


def _git_sha() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "soilgsd"], capture_output=True, text=True).stdout
        return sha.stdout.strip() + ("+dirty" if dirty.strip() else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _features(dataset: Dataset, names: list[str], workers: int) -> PhotoFeatures:
    """Per-photo features of every photo; several extractors are concatenated column-wise."""
    tables = [photo_features(FEATURES[n](), dataset.photos, workers=workers) for n in names]
    return PhotoFeatures(tables[0].photos, np.hstack([t.values for t in tables]))


def cmd_inventory(args: argparse.Namespace) -> None:
    """Photos per camera and split, with stored size and effective pixels per millimetre."""
    dataset = KaggleFiles().load()
    seen: Counter = Counter()
    for photo in dataset.photos:
        image = open_photo(photo.path)
        split = "train" if photo.sample_id in dataset.train_ids else "test"
        ppm = photo.camera.effective_ppm(*image.size)
        seen[(split, photo.camera.name, max(image.size), min(image.size), round(ppm, 2))] += 1
    print("split  camera                    long  short  eff_ppm  photos")
    for (split, cam, long_side, short_side, ppm), n in sorted(seen.items()):
        print(f"{split:6} {cam:25} {long_side:5} {short_side:6} {ppm:8.2f} {n:7}")
    print(f"train samples {len(dataset.train_ids)}, test samples {len(dataset.test_ids)}, photos {len(dataset.photos)}")
    groups = site_groups(list(dataset.train_ids))
    print("site groups:", {g: [s for s in dataset.train_ids if groups[s] == g] for g in sorted(set(groups.values()))})


def cmd_features(args: argparse.Namespace) -> None:
    """Fill the feature cache."""
    dataset = KaggleFiles().load()
    table = _features(dataset, args.features, args.workers)
    print(f"{args.features}: {table.values.shape[0]} photos x {table.values.shape[1]} features")


def cmd_evaluate(args: argparse.Namespace) -> None:
    """Cross-validate one configuration under each scheme; ``--name`` saves ``runs/<name>.json``."""
    dataset = KaggleFiles().load()
    table = _features(dataset, args.features, args.workers)
    params = _params(args.param)
    options = FitOptions(unit=args.unit, aggregate=args.aggregate)
    run = {
        "name": args.name, "features": args.features, "model": args.model, "params": params,
        "unit": args.unit, "aggregate": args.aggregate, "sha": _git_sha(),
        "created": datetime.now(UTC).isoformat(timespec="seconds"), "schemes": {},
    }  # fmt: skip
    for scheme in args.schemes:
        scored = cross_validate(dataset, table, lambda: MODELS[args.model](**params), scheme, options)
        run["schemes"][scheme] = scored.to_json()
        worst = sorted(zip(scored.scores, scored.units, strict=True), reverse=True)[:3]
        worst_text = [(u[0], round(s, 1)) for s, u in worst]
        print(f"{scheme:7} EMD {scored.mean:7.3f}  (n={len(scored.scores)}; worst {worst_text})")
    if args.name:
        RUNS.mkdir(exist_ok=True)
        (RUNS / f"{args.name}.json").write_text(json.dumps(run, indent=1))


def cmd_compare(args: argparse.Namespace) -> None:
    """Paired site-group bootstrap of a baseline run against a candidate, per scheme."""
    a, b = (json.loads(Path(p).read_text()) for p in (args.baseline, args.candidate))
    dataset = KaggleFiles().load()
    groups = site_groups(list(dataset.train_ids))
    for scheme in SCHEMES:
        if scheme in a["schemes"] and scheme in b["schemes"]:
            c = compare(a["schemes"][scheme], b["schemes"][scheme], groups)
            print(
                f"{scheme:7} {c.mean_a:7.3f} -> {c.mean_b:7.3f}  gain {c.gain:+.3f}"
                f"  95% CI [{c.ci_low:+.3f}, {c.ci_high:+.3f}]"
                f"  groups better {c.groups_better}/{c.groups_total}  adopt={c.adopt}"
            )


def cmd_predict(args: argparse.Namespace) -> None:
    """Fit on every training soil and write a checked submission for the test soils."""
    dataset = KaggleFiles().load()
    table = _features(dataset, args.features, args.workers)
    options = FitOptions(unit=args.unit, aggregate=args.aggregate)
    model = fit_model(
        MODELS[args.model](**_params(args.param)), table, dataset.train_ids, dataset.train_curves, options
    )
    preds = predict_samples(model, table, dataset.test_ids, options)
    curves = np.asarray([preds[s] for s in dataset.test_ids])
    write_submission(args.out, dataset.test_ids, curves)
    problems = check_submission(args.out, dataset.test_ids)
    print(f"wrote {args.out} ({len(curves)} rows); check: {problems if problems else 'OK'}")
    for sid, curve in zip(dataset.test_ids, curves, strict=True):
        print(f"  {sid:28} " + " ".join(f"{v:6.1f}" for v in curve))


def cmd_check(args: argparse.Namespace) -> None:
    """Validate a submission file against Kaggle's rejection rules."""
    problems = check_submission(Path(args.path), KaggleFiles().load().test_ids)
    print("OK" if not problems else "\n".join(problems))
    sys.exit(1 if problems else 0)


def _model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--features", nargs="+", default=["texture"], choices=sorted(FEATURES))
    p.add_argument("--model", default="ridge", choices=sorted(MODELS))
    p.add_argument("--param", action="append", default=[], help="model keyword, e.g. alpha=30 (repeatable)")
    p.add_argument("--unit", default="sample", choices=["sample", "photo"])
    p.add_argument("--aggregate", default="median", choices=["median", "mean"])
    p.add_argument("--workers", type=int, default=4)


def main(argv: list[str] | None = None) -> None:
    """Entry point for ``python -m soilgsd``."""
    parser = argparse.ArgumentParser(prog="soilgsd", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inventory", help=cmd_inventory.__doc__).set_defaults(func=cmd_inventory)
    p = sub.add_parser("features", help=cmd_features.__doc__)
    p.add_argument("--features", nargs="+", default=["texture"], choices=sorted(FEATURES))
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(func=cmd_features)
    p = sub.add_parser("evaluate", help=cmd_evaluate.__doc__)
    _model_args(p)
    p.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=SCHEMES)
    p.add_argument("--name", default="")
    p.set_defaults(func=cmd_evaluate)
    p = sub.add_parser("compare", help=cmd_compare.__doc__)
    p.add_argument("baseline")
    p.add_argument("candidate")
    p.set_defaults(func=cmd_compare)
    p = sub.add_parser("predict", help=cmd_predict.__doc__)
    _model_args(p)
    p.add_argument("--out", type=Path, default=Path("submissions/submission.csv"))
    p.set_defaults(func=cmd_predict)
    p = sub.add_parser("check-submission", help=cmd_check.__doc__)
    p.add_argument("path")
    p.set_defaults(func=cmd_check)
    args = parser.parse_args(argv)
    args.func(args)

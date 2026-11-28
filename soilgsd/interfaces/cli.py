"""Command-line interface: the only place where adapters are wired to the application layer.

Run ``.venv/bin/python -m soilgsd <command> --help`` for each command's options. Deliberate errors
(:class:`~soilgsd.domain.errors.SoilGsdError`) are reported as one line on stderr with exit code 2; a failed
submission check exits with 1.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from soilgsd import __version__
from soilgsd.adapters.cooccurrence import CooccurrenceFeatures
from soilgsd.adapters.deep import DeepFeatures
from soilgsd.adapters.feature_cache import FeatureCache
from soilgsd.adapters.files import KaggleFiles, read_curves
from soilgsd.adapters.granulometry import GranulometryFeatures, visible_quantile_mm
from soilgsd.adapters.images import PhotoScaler, ScaleSpec, atomic_write_bytes, open_photo
from soilgsd.adapters.models import KnnMedian, MedianCurve, ModelBuilder, RidgeLogitPca, ridge_knn_blend
from soilgsd.adapters.submission import check_submission, write_submission
from soilgsd.adapters.texture import TextureFeatures
from soilgsd.application.ports import CurveModel, Dataset, FeatureExtractor, PhotoFeatures
from soilgsd.application.predict import Aggregate, FitOptions, Unit, fit_model, predict_samples, sample_means
from soilgsd.application.validation import (
    Comparison,
    Scheme,
    Scored,
    adoption,
    blend_scored,
    compare,
    cross_validate,
)
from soilgsd.domain.errors import ConfigurationError, DataError, SoilGsdError
from soilgsd.domain.grid import repair
from soilgsd.domain.priors import PriorRules
from soilgsd.domain.samples import site_groups

COARSE_SIZES_MM = (2.0, 3.5, 6.3, 11.0, 20.0, 35.0, 63.0)
"""Granulometry sizes at 9 px and above at 4.5 px/mm, where camera sharpening matters less."""

FEATURES: dict[str, Callable[[], FeatureExtractor]] = {
    "texture": TextureFeatures,
    "texture-colour": lambda: TextureFeatures(with_colour=True),
    "texture-q75": lambda: TextureFeatures(scaler=PhotoScaler(ScaleSpec(degrade_quality=75))),
    "granulometry": GranulometryFeatures,
    "granulometry-coarse": lambda: GranulometryFeatures(sizes_mm=COARSE_SIZES_MM, flatten_mm=40.0),
    "dinov2": DeepFeatures,
    "cooc": CooccurrenceFeatures,
    "glcm": lambda: CooccurrenceFeatures(lbp_mm=()),
    "lbp": lambda: CooccurrenceFeatures(glcm_mm=()),
}
"""Named feature extractors; ``--features a b`` concatenates them column-wise."""

MODELS: dict[str, ModelBuilder] = {
    "median": MedianCurve,
    "knn": KnnMedian,
    "ridge": RidgeLogitPca,
    "ridge+knn": ridge_knn_blend,
}
"""Named model constructors; keyword hyper-parameters come from ``--param name=value``."""

TEXTURE_SUBSETS: tuple[tuple[str, ...], ...] = (
    ("std", "grad"), ("std",), ("dog", "std", "grad"), ("std", "grad", "shape"), ("dog", "std"),
)  # fmt: skip
"""Feature-group subsets registered as ``texture-<groups>`` (ablations of the full texture vector)."""


def _texture_subset(groups: tuple[str, ...]) -> Callable[[], FeatureExtractor]:
    def build() -> FeatureExtractor:
        return TextureFeatures(groups=groups)

    return build


FEATURES.update({f"texture-{'-'.join(g)}": _texture_subset(g) for g in TEXTURE_SUBSETS})

RUNS = Path("runs")
"""Where ``evaluate --name`` stores run records."""

ParamValue = int | float | str


def parse_params(pairs: Sequence[str]) -> dict[str, ParamValue]:
    """``["alpha=30", "k=5"]`` -> ``{"alpha": 30, "k": 5}``; values become int, float or stay text.

    Raises:
        ConfigurationError: an item without ``=`` or with an empty name.
    """
    out: dict[str, ParamValue] = {}
    for pair in pairs:
        key, sep, text = pair.partition("=")
        if not sep or not key.strip():
            raise ConfigurationError(f"--param expects name=value, got {pair!r}")
        value: ParamValue
        try:
            value = int(text)
        except ValueError:
            try:
                value = float(text)
            except ValueError:
                value = text
        out[key.strip()] = value
    return out


def build_model(name: str, params: dict[str, ParamValue]) -> CurveModel:
    """Instantiate a registered model.

    Raises:
        ConfigurationError: unknown model or unknown hyper-parameter.
    """
    try:
        builder = MODELS[name]
    except KeyError:
        raise ConfigurationError(f"unknown model {name!r}; choose from {sorted(MODELS)}") from None
    try:
        return builder(**params)
    except TypeError as exc:
        raise ConfigurationError(f"model {name!r}: {exc}") from None


def git_sha() -> str:
    """Short HEAD sha, with ``+dirty`` when the package has uncommitted changes; ``unknown`` outside git."""
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "soilgsd"], capture_output=True, text=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
    return sha.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")


def load_features(dataset: Dataset, names: Sequence[str], workers: int) -> PhotoFeatures:
    """Per-photo features of every photo; several extractors are concatenated column-wise."""
    tables = [FeatureCache(FEATURES[n](), workers=workers).features(dataset.photos) for n in names]
    combined = tables[0]
    for table in tables[1:]:
        combined = combined.hstack(table)
    return combined


def load_run(path: str | Path) -> dict[str, Scored]:
    """Schemes of a saved run.

    Raises:
        DataError: missing or malformed file.
    """
    try:
        record = json.loads(Path(path).read_text())
        return {scheme: Scored.from_json(data) for scheme, data in record["schemes"].items()}
    except (OSError, json.JSONDecodeError, KeyError, AttributeError) as exc:
        raise DataError(f"cannot read run {path}: {exc!r}") from None


def _options(args: argparse.Namespace) -> FitOptions:
    return FitOptions(unit=Unit(args.unit), aggregate=Aggregate(args.aggregate), balance=args.balance)


def cmd_inventory(args: argparse.Namespace) -> int:
    """Photos per camera and split, with stored size and effective pixels per millimetre."""
    dataset = KaggleFiles().load()
    seen: Counter[tuple[str, str, int, int, float]] = Counter()
    for photo in dataset.photos:
        width, height = open_photo(photo.path).size
        split = "train" if photo.sample_id in dataset.train_ids else "test"
        seen[(split, photo.camera.name, max(width, height), min(width, height),
              round(photo.camera.effective_ppm(width, height), 2))] += 1  # fmt: skip
    print("split  camera                    long  short  eff_ppm  photos")
    for (split, camera, long_side, short_side, ppm), n in sorted(seen.items()):
        print(f"{split:6} {camera:25} {long_side:5} {short_side:6} {ppm:8.2f} {n:7}")
    print(f"train samples {len(dataset.train_ids)}, test samples {len(dataset.test_ids)}, photos {len(dataset.photos)}")
    groups = site_groups(dataset.train_ids)
    for group in sorted(set(groups.values())):
        print(f"  site group {group:2}: {' '.join(s for s in dataset.train_ids if groups[s] == group)}")
    return 0


def cmd_features(args: argparse.Namespace) -> int:
    """Fill the feature cache."""
    table = load_features(KaggleFiles().load(), args.features, args.workers)
    print(f"{' + '.join(args.features)}: {len(table.photos)} photos x {table.width} features")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    """Cross-validate one configuration under each scheme; ``--name`` saves ``runs/<name>.json``."""
    dataset = KaggleFiles().load()
    table = load_features(dataset, args.features, args.workers)
    params = parse_params(args.param)
    build_model(args.model, params)  # fail fast on bad parameters
    options = _options(args)
    record: dict[str, Any] = {
        "name": args.name, "features": args.features, "model": args.model, "params": params,
        "unit": str(options.unit), "aggregate": str(options.aggregate), "balance": options.balance, "sha": git_sha(),
        "version": __version__, "created": datetime.now(UTC).isoformat(timespec="seconds"), "schemes": {},
    }  # fmt: skip
    for scheme in map(Scheme, args.schemes):
        scored = cross_validate(dataset, table, lambda: build_model(args.model, params), scheme, options)
        record["schemes"][str(scheme)] = scored.to_json()
        worst = ", ".join(f"{u.sample_id} {u.emd:.1f}" for u in scored.worst())
        print(f"{scheme:7} EMD {scored.mean:7.3f}  (n={len(scored.units)}; worst: {worst})")
    if args.name:
        atomic_write_bytes(RUNS / f"{args.name}.json", json.dumps(record, indent=1).encode())
    return 0


def _print_comparison(scheme: str, c: Comparison) -> None:
    print(
        f"{scheme:7} {c.mean_a:7.3f} -> {c.mean_b:7.3f}  gain {c.gain:+.3f}  95% CI [{c.ci_low:+.3f}, {c.ci_high:+.3f}]"
        f"  groups better {c.groups_better}/{c.groups_total}"
    )


def cmd_compare(args: argparse.Namespace) -> int:
    """Paired site-group bootstrap of a baseline run against a candidate, per scheme, and the adoption decision."""
    a, b = load_run(args.baseline), load_run(args.candidate)
    groups = site_groups(KaggleFiles().load().train_ids)
    results: dict[str, Comparison] = {}
    for scheme in Scheme:
        if scheme in a and scheme in b:
            results[scheme] = compare(a[scheme], b[scheme], groups)
            _print_comparison(scheme, results[scheme])
    if Scheme.SITE in results:
        decision = adoption(results[Scheme.SITE], results.get(Scheme.CAMERA))
        print(f"adopt: {'yes' if decision else 'no'} (site CI above 0 and camera gain >= 0)")
    else:
        print("adopt: undecided (both runs need the site scheme)")
    return 0


def _weights(raw: Sequence[float] | None, n: int) -> list[float]:
    if raw is None:
        return [1.0] * n
    if len(raw) != n:
        raise ConfigurationError(f"{len(raw)} weights for {n} inputs")
    return list(raw)


def cmd_blend_runs(args: argparse.Namespace) -> int:
    """Average the held-out curves of saved runs (fixed weights) and score the blend per scheme."""
    dataset = KaggleFiles().load()
    runs = [load_run(p) for p in args.runs]
    weights = _weights(args.weights, len(runs))
    record: dict[str, Any] = {
        "name": args.name, "blend_of": args.runs, "weights": weights, "sha": git_sha(), "version": __version__,
        "created": datetime.now(UTC).isoformat(timespec="seconds"), "schemes": {},
    }  # fmt: skip
    for scheme in Scheme:
        if all(scheme in r for r in runs):
            scored = blend_scored([r[scheme] for r in runs], weights, dataset)
            record["schemes"][str(scheme)] = scored.to_json()
            print(f"{scheme:7} EMD {scored.mean:7.3f}  (n={len(scored.units)})")
    if args.name:
        atomic_write_bytes(RUNS / f"{args.name}.json", json.dumps(record, indent=1).encode())
    return 0


def cmd_blend_submissions(args: argparse.Namespace) -> int:
    """Average submission files (fixed weights) into a new, checked submission."""
    dataset = KaggleFiles().load()
    weights = np.asarray(_weights(args.weights, len(args.files)), dtype=np.float64)
    tables = []
    for path in args.files:
        ids, curves = read_curves(Path(path))
        if sorted(ids) != sorted(dataset.test_ids):
            raise DataError(f"{path} does not cover exactly the test ids")
        lookup = dict(zip(ids, curves, strict=True))
        tables.append(np.asarray([lookup[s] for s in dataset.test_ids]))
    blended = np.tensordot(weights / weights.sum(), np.stack(tables), axes=1)
    write_submission(args.out, dataset.test_ids, repair(blended))
    problems = check_submission(args.out, dataset.test_ids)
    print(f"wrote {args.out}; check: {'; '.join(problems) if problems else 'OK'}")
    return 1 if problems else 0


def visible_medians(dataset: Dataset, workers: int) -> dict[str, float]:
    """Visible median grain size (mm) of every sample, from the coarse granulometry features averaged over photos."""
    extractor = FEATURES["granulometry-coarse"]()
    if not isinstance(extractor, GranulometryFeatures):
        raise ConfigurationError("granulometry-coarse must be a GranulometryFeatures extractor")
    table = FeatureCache(extractor, workers=workers).features(dataset.photos)
    means, ids = sample_means(table, [*dataset.train_ids, *dataset.test_ids])
    return {sid: visible_quantile_mm(row, extractor.sizes_mm) for sid, row in zip(ids, means, strict=True)}


def cmd_apply_priors(args: argparse.Namespace) -> int:
    """Apply the fixed physical rules (clean sand, coarse shift; soilgsd/domain/priors.py) to a submission file."""
    dataset = KaggleFiles().load()
    ids, curves = read_curves(Path(args.base))
    if sorted(ids) != sorted(dataset.test_ids):
        raise DataError(f"{args.base} does not cover exactly the test ids")
    rules = PriorRules()
    d50 = visible_medians(dataset, args.workers)
    train_max = max(d50[s] for s in dataset.train_ids)
    lookup = dict(zip(ids, curves, strict=True))
    out = []
    print(f"training maximum visible d50 {train_max:.2f} mm")
    print(f"{'soil':28} {'sand w':>6} {'d50vis':>6} {'ratio':>5}  curve after the rules")
    for sid in dataset.test_ids:
        base = repair(lookup[sid])
        ratio = d50[sid] / train_max
        new = rules.apply(base, coarse_ratio=ratio)
        out.append(new)
        print(f"{sid[:28]:28} {rules.sand_weight(base):6.2f} {d50[sid]:6.2f} {ratio:5.2f}  "
              + " ".join(f"{v:5.1f}" for v in new))  # fmt: skip
    write_submission(args.out, dataset.test_ids, np.asarray(out))
    problems = check_submission(args.out, dataset.test_ids)
    print(f"wrote {args.out}; check: {'; '.join(problems) if problems else 'OK'}")
    return 1 if problems else 0


def cmd_predict(args: argparse.Namespace) -> int:
    """Fit on every training soil and write a checked submission for the test soils."""
    dataset = KaggleFiles().load()
    table = load_features(dataset, args.features, args.workers)
    options = _options(args)
    model = build_model(args.model, parse_params(args.param))
    fit_model(model, table, dataset.train_ids, dataset.train_curves, options)
    preds = predict_samples(model, table, dataset.test_ids, options)
    missing = [s for s in dataset.test_ids if s not in preds]
    if missing:
        raise DataError(f"no prediction for {missing}")
    curves = np.asarray([preds[s] for s in dataset.test_ids])
    write_submission(args.out, dataset.test_ids, curves)
    problems = check_submission(args.out, dataset.test_ids)
    print(f"wrote {args.out} ({len(curves)} rows); check: {'; '.join(problems) if problems else 'OK'}")
    for sid, curve in zip(dataset.test_ids, curves, strict=True):
        print(f"  {sid:28} " + " ".join(f"{v:6.1f}" for v in curve))
    return 1 if problems else 0


def cmd_check(args: argparse.Namespace) -> int:
    """Validate a submission file against Kaggle's rejection rules; exit 1 when it would be rejected."""
    problems = check_submission(Path(args.path), KaggleFiles().load().test_ids)
    print("\n".join(problems) if problems else "OK")
    return 1 if problems else 0


def _add_model_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--features", nargs="+", default=["texture"], choices=sorted(FEATURES))
    parser.add_argument("--model", default="ridge", choices=sorted(MODELS))
    parser.add_argument("--param", action="append", default=[], help="model keyword, e.g. alpha=30 (repeatable)")
    parser.add_argument("--unit", default=Unit.SAMPLE.value, choices=[u.value for u in Unit])
    parser.add_argument("--aggregate", default=Aggregate.MEDIAN.value, choices=[a.value for a in Aggregate])
    parser.add_argument("--balance", action="store_true", help="balance training sites (weights / neighbour caps)")
    parser.add_argument("--workers", type=int, default=4, help="feature worker processes (keep <= 4)")


def build_parser() -> argparse.ArgumentParser:
    """The argument parser with every sub-command."""
    parser = argparse.ArgumentParser(prog="soilgsd", description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inventory", help=cmd_inventory.__doc__).set_defaults(func=cmd_inventory)
    p = sub.add_parser("features", help=cmd_features.__doc__)
    p.add_argument("--features", nargs="+", default=["texture"], choices=sorted(FEATURES))
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(func=cmd_features)
    p = sub.add_parser("evaluate", help=cmd_evaluate.__doc__)
    _add_model_options(p)
    p.add_argument("--schemes", nargs="+", default=[s.value for s in Scheme], choices=[s.value for s in Scheme])
    p.add_argument("--name", default="", help="save the run as runs/<name>.json")
    p.set_defaults(func=cmd_evaluate)
    p = sub.add_parser("compare", help=cmd_compare.__doc__)
    p.add_argument("baseline")
    p.add_argument("candidate")
    p.set_defaults(func=cmd_compare)
    p = sub.add_parser("predict", help=cmd_predict.__doc__)
    _add_model_options(p)
    p.add_argument("--out", type=Path, default=Path("submissions/submission.csv"))
    p.set_defaults(func=cmd_predict)
    p = sub.add_parser("blend-runs", help=cmd_blend_runs.__doc__)
    p.add_argument("runs", nargs="+")
    p.add_argument("--weights", type=float, nargs="+")
    p.add_argument("--name", default="", help="save the blend as runs/<name>.json")
    p.set_defaults(func=cmd_blend_runs)
    p = sub.add_parser("blend-submissions", help=cmd_blend_submissions.__doc__)
    p.add_argument("files", nargs="+")
    p.add_argument("--weights", type=float, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_blend_submissions)
    p = sub.add_parser("apply-priors", help=cmd_apply_priors.__doc__)
    p.add_argument("base", help="submission CSV to post-process")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(func=cmd_apply_priors)
    p = sub.add_parser("check-submission", help=cmd_check.__doc__)
    p.add_argument("path")
    p.set_defaults(func=cmd_check)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point for ``python -m soilgsd``; exits with the command's status."""
    args = build_parser().parse_args(argv)
    try:
        status = args.func(args)
    except SoilGsdError as exc:
        print(f"soilgsd {args.command}: {type(exc).__name__}: {exc}", file=sys.stderr)
        status = 2
    sys.exit(status)

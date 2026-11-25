# Architecture

Clean architecture: dependencies point inwards only. `tests/test_architecture.py` fails if an inner layer imports an
outer one, or if `domain`/`application` import anything but the standard library and numpy.

```
soilgsd/
  domain/          pure rules, numpy only
    errors.py        SoilGsdError -> DataError, ConfigurationError, NotFittedError
    grid.py          support points, log weights, as_curves, repair (clip + isotonic + 100 at 200 mm), fractions
    metric.py        the competition EMD, weighted per-point median
    samples.py       Camera (effective ppm), Photo, file-name parsing, site groups
  application/     use cases, numpy only; reaches adapters through ports
    ports.py         Dataset, PhotoFeatures (validated); protocols DatasetSource, FeatureExtractor, CurveModel
    predict.py       Unit, Aggregate, FitOptions; fit_model, predict_samples
    validation.py    Scheme, UnitScore, Scored; cross_validate, compare (site-group bootstrap), adoption,
                     blend_scored (fixed-weight curve averages of saved runs)
  adapters/        everything with I/O or third-party libraries
    files.py         KaggleFiles: reads data/raw (labels, cameras, photos)
    images.py        ScaleSpec, PhotoScaler (EXIF, crop, area resampling to px/mm, PNG cache), atomic writes
    texture.py       TextureFeatures: multi-scale texture in millimetres
    granulometry.py  GranulometryFeatures: bright/dark morphological pattern spectra in millimetres
    deep.py          DeepFeatures: frozen DINOv2 embeddings of grey tiles (torch/timm imported lazily, MPS)
    feature_cache.py FeatureCache: per-extractor .npz of per-photo features, filled in parallel
    models.py        BaseCurveModel (ABC); MedianCurve, KnnMedian, RidgeLogitPca, Blend
    submission.py    write_submission, check_submission
  interfaces/
    cli.py           the only place adapters are wired; registries FEATURES and MODELS; error -> exit 2
```

## Data flow

```
photo (any camera) ── EXIF rotate, first frame, centre 60% ──► resample to 4.5 px/mm (PhotoScaler, cached PNG)
        │
        ▼
FeatureExtractor.extract(photo) ──► per-photo vector (FeatureCache: data/cache/features/<name>.v2.npz)
        │
        ▼  Unit.SAMPLE: mean vector per soil        Unit.PHOTO: one row per photo
CurveModel.fit / predict ──► raw curves ──► repair ──► (photo unit: Aggregate over photos)
        │
        ├── cross_validate(Scheme) ──► runs/<name>.json ──► compare ──► adoption
        └── predict ──► submissions/<name>.csv ──► check_submission
```

## Conventions

- **Errors.** Raise `DataError` for bad inputs (files, photos, caches, run records), `ConfigurationError` for bad
  options or parameters, `NotFittedError` for misuse of a model. Wrap third-party exceptions with `raise ... from`.
  The CLI turns any `SoilGsdError` into one stderr line and exit status 2; anything else is a bug and keeps its
  traceback.
- **Validation at the boundary.** Containers and parameter objects validate in `__post_init__` or `__init__`, so a
  constructed object is always usable.
- **Choices are enums.** Schemes, training units and aggregations are `StrEnum`s, never free strings.
- **Writes are atomic** (`atomic_write_bytes`): a crash or a parallel worker can never leave a half-written cache,
  run record or submission.
- **Typing.** Every function is annotated; `mypy --strict` must pass (sklearn and scipy are untyped and ignored).

## Adding things

- **A feature extractor:** a frozen dataclass in `adapters/` with `name` (unique, covers every parameter: it is the
  cache key) and `extract(photo) -> FloatArray`; set `max_workers = 1` if it holds a GPU model. Register it in `FEATURES` in `interfaces/cli.py`; `--features a b`
  concatenates extractors.
- **A model:** subclass `BaseCurveModel` in `adapters/models.py`, implement `name`, `_fit` and `_predict` (raw
  (n, 11) curves; the caller repairs), validate hyper-parameters in `__init__`. Register it in `MODELS`;
  hyper-parameters arrive as `--param key=value`.
- **A validation scheme:** add a `Scheme` member, extend `folds` and `cross_validate`, add a test.

## Caches

`data/cache/scaled/<spec>/` (scaled PNGs) and `data/cache/features/` (per-photo features). Both derive from
competition data, are gitignored and can be deleted at any time; corrupt entries are rebuilt automatically.

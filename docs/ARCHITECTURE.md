# Architecture

Clean architecture: dependencies point inwards only. `tests/test_architecture.py` fails if an inner layer
imports an outer one, or if `domain`/`application` import anything but the standard library and numpy.

```
soilgsd/
  domain/        pure rules, numpy only
    grid.py        support points, log weights, repair (clip + isotonic + 100 at 200 mm), class fractions
    metric.py      the competition EMD, per-point weighted median
    samples.py     Camera (effective ppm), Photo, file-name parsing, site groups
  application/   use cases, numpy only; talks to adapters through ports
    ports.py       Dataset, PhotoFeatures; protocols DatasetSource, FeatureExtractor, CurveModel
    predict.py     fit on photos or sample means, predict and aggregate per sample, repair
    validation.py  loso / site / camera cross-validation, paired site-group bootstrap (adoption rule)
  adapters/      everything with I/O or third-party libraries
    files.py       reads data/raw (labels, cameras, photos)
    images.py      EXIF rotation, centre crop, area resampling to a common px/mm, PNG cache
    texture.py     multi-scale texture features in millimetres (DoG bands, local std, gradients, spectrum)
    feature_cache.py  per-extractor .npz cache of per-photo features, filled in parallel
    models.py      MedianCurve, KnnMedian, RidgeLogitPca, Blend
    submission.py  write and check submission CSVs
  interfaces/
    cli.py         the only place adapters are wired; registries FEATURES and MODELS
```

## Data flow

```
photo (any camera) ── EXIF rotate, first frame, centre 60% ──► resample to 4.5 px/mm (cache)
        │
        ▼
FeatureExtractor.extract(photo) ──► per-photo vector (cache: data/cache/features/<name>.npz)
        │
        ▼  unit = "sample": mean vector per soil      unit = "photo": one row per photo
CurveModel.fit / predict ──► raw curves ──► repair ──► (photo unit: per-point median over photos)
        │
        ├── cross_validate(scheme) ──► runs/<name>.json ──► compare (bootstrap over site groups)
        └── predict ──► submissions/<name>.csv ──► check_submission
```

## Adding things

- **A feature extractor:** a frozen dataclass in `adapters/` with `name` (unique, includes every parameter, used
  as the cache key) and `extract(photo) -> np.ndarray`. Register it in `FEATURES` in `interfaces/cli.py`.
  `--features a b` concatenates extractors.
- **A model:** a class in `adapters/models.py` with `name`, `fit(X, Y)` and `predict(X)` returning raw (n, 11)
  curves; the caller repairs. Register it in `MODELS`; hyper-parameters arrive as `--param key=value`.
- **A validation scheme:** extend `folds` and `cross_validate` in `application/validation.py`, add a test.

## Caches

`data/cache/scaled/<spec>/` (scaled PNGs) and `data/cache/features/` (per-photo features). Both derive from
competition data, are gitignored, and can be deleted at any time. `SOILGSD_DATA` and `SOILGSD_CACHE` move them.

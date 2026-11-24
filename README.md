# Predicting Soil Grain Size Distributions from Photos

[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![Validation: site-grouped CV](https://img.shields.io/badge/validation-site--grouped%20CV-informational.svg)

A personal entry to the Kaggle competition
[Predicting Soil Grain Size Distributions from Images](https://www.kaggle.com/competitions/soil-grain-size-from-photos/),
hosted by BOKU University Vienna for the EU project GRID.

From a few close-range phone photos of a soil sample, predict its grading curve: the percentage of mass finer than
each of eleven diameters from 0.002 mm (clay) to 200 mm (cobbles). There are 24 training soils and 10 test soils.
The score is the log-weighted earth mover's distance between the true and predicted curves, i.e. the area between
them on a log-diameter axis (lower is better, 0 to 500). The competition closes on 2026-11-30.

> **Status (2026-11-24):** pipeline, metric replica, three validation schemes and first models in place. Best
> site-grouped CV EMD **40.98** (ridge on logit-PCA blended with a kNN median, on millimetre-scale texture features);
> the per-point median curve scores 112.87. First candidate submission written, not yet submitted.

## Contents

- [Approach](#approach)
- [Results](#results)
- [Quick start](#quick-start)
- [Commands](#commands)
- [Validation](#validation)
- [Repository layout](#repository-layout)
- [Documentation](#documentation)
- [Licences and data](#licences-and-data)

## Approach

```
photo (Motorola / Samsung for training, iPhone for test)
  │  EXIF rotation, first frame, centre 60% (no tray frame)
  │  effective px/mm = csv ppm x stored size / native size   (the host downsampled the training photos)
  ▼
area-resample to a common 4.5 px/mm
  ▼
texture in millimetres: DoG band energies 0.25-16 mm, local std 1-32 mm, gradients,
radial spectrum in cycles/mm, grey-histogram shape    (grey standardised per photo; colour opt-in)
  │  mean over the soil's photos
  ▼
ridge -> first 3 PCs of logit(curve)    +    per-point median of the 5 nearest soils
  │  mean of the two curves
  ▼
repair: clip to [0, 100], isotonic regression, 100 at 200 mm  ──►  submission.csv
```

1. **Measure in millimetres.** The training photos were downsampled by the host while `ppm.csv` lists native
   resolutions, and the test photos come from other phones at native resolution. Bringing every photo to the same
   pixels per millimetre makes a 2 mm grain look the same everywhere.
2. **Small models.** With 24 labels and 13 sites, a ridge regression onto three curve components and a
   nearest-neighbour median are as far as the data supports.
3. **Valid by construction.** Every curve is projected onto the set Kaggle accepts before it is scored or written.
4. **Validate like the test.** Test soils come from unseen sites and unseen phones, so the primary score holds out
   whole site groups, and a second one also holds out the camera.

## Results

Mean EMD, lower is better. Full table, including variants that did not help, in [docs/DESIGN.md](docs/DESIGN.md#4-results).

| Model | Leave one soil out | Leave one site out | Site and camera out |
| :--- | ---: | ---: | ---: |
| Ridge on logit-PCA(3) + kNN median (k 5), mean | **36.88** | **40.98** | **40.55** |
| kNN per-point median, k 5 | 37.38 | 42.10 | 42.04 |
| Ridge on logit-PCA(3), alpha 30 | 39.65 | 42.72 | 42.70 |
| Per-point median of the training curves | 97.25 | 112.87 | 118.43 |

## Quick start

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), the [Kaggle CLI](https://github.com/Kaggle/kaggle-api)
with the competition rules accepted, about 1 GB of free disk.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt

kaggle competitions download soil-grain-size-from-photos -p data/raw
(cd data/raw && unzip -o *.zip && rm *.zip)

.venv/bin/python -m soilgsd inventory                 # cameras, effective px/mm, site groups
.venv/bin/python -m soilgsd features                  # ~1.5 min with 4 workers
.venv/bin/python -m soilgsd evaluate --model ridge+knn --param alpha=30 --name blend
.venv/bin/python -m soilgsd predict  --model ridge+knn --param alpha=30 --out submissions/v1_ridge_knn.csv
.venv/bin/python -m pytest
```

## Commands

All run as `.venv/bin/python -m soilgsd <command>`.

| Command | Does |
|---|---|
| `inventory` | Photos per camera and split, stored size, effective px/mm, site groups |
| `features [--features NAME ...]` | Compute and cache per-photo features |
| `evaluate [--features ...] [--model M] [--param k=v] [--unit sample\|photo] [--schemes ...] [--name N]` | Cross-validate; `--name` saves `runs/N.json` |
| `compare runs/a.json runs/b.json` | Paired site-group bootstrap per scheme and the adoption decision |
| `predict [same options] --out PATH` | Fit on all training soils, write and check a submission |
| `check-submission PATH` | Kaggle's rejection rules |

Feature extractors: `texture`, `texture-colour`, `texture-q75`. Models: `median`, `knn`, `ridge`, `ridge+knn`.

## Validation

- **Schemes.** `loso` leaves one soil out. `site` leaves one site group out (same letter and id gap at most 12;
  13 groups), because every test soil is from a site absent from training and soils of one site are near-twins.
  `camera` also trains on one phone's photos and predicts the other's, as a proxy for the iPhone test photos.
- **Adoption rule.** A change is adopted when the bootstrap 95% interval (resampling site groups) of its `site`
  gain lies above zero and `camera` does not get worse. With 13 groups only gains of about 2 EMD or more can pass.
- **Leaderboard.** The public leaderboard is 3 fixed soils and is heavily probed; it is a check, not a criterion.

## Repository layout

```
soilgsd/
  domain/        support points, metric, curve repair, cameras, file names, site groups (numpy only)
  application/   ports, fitting and per-sample prediction, cross-validation, bootstrap comparison
  adapters/      file reading, image scaling, texture features, feature cache, models, submission files
  interfaces/    command-line interface: the only place adapters are wired together
tests/           pytest, mirroring the package; tests marked `data` skip without data/raw
docs/            competition rules and rulings, data facts, architecture, design log, submission guide
scripts/         one-off analyses (experiments/)
```

## Documentation

| File | Contents |
|---|---|
| [docs/COMPETITION.md](docs/COMPETITION.md) | Task, metric, limits, host rulings (what is ineligible) |
| [docs/DATA.md](docs/DATA.md) | Measured facts: cameras, scale, file names, labels, test soils |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Layers, data flow, how to add extractors and models |
| [docs/DESIGN.md](docs/DESIGN.md) | Decisions, every result, findings, ideas |
| [docs/SUBMISSION.md](docs/SUBMISSION.md) | How a submission is made and recorded |

## Licences and data

Code: MIT. Competition data may be used for the competition and non-commercial research only; it is not included in
this repository and must be downloaded from Kaggle. Public notebooks were read for ideas only (credited in
`docs/DESIGN.md`); none of their code is included.

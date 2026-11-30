# Predicting Soil Grain Size Distributions from Photos

[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![Typing: mypy strict](https://img.shields.io/badge/typing-mypy%20strict-blue.svg)
![Validation: site-grouped CV](https://img.shields.io/badge/validation-site--grouped%20CV-informational.svg)

A personal entry to the Kaggle competition
[Predicting Soil Grain Size Distributions from Images](https://www.kaggle.com/competitions/soil-grain-size-from-photos/),
hosted by BOKU University Vienna for the EU project GRID.

The task: from three to eight close-range phone photos of a soil sample, predict its grading curve, the percentage of
mass finer than each of eleven diameters from 0.002 mm (clay) to 200 mm (cobbles). There are 24 training soils and 10
test soils. The score is a log-weighted earth mover's distance: the area between the true and predicted curves on a
log-diameter axis, from 0 (perfect) to 500. The competition closes on 2026-11-30 at 11:00 UTC; only the private
leaderboard (7 of the 10 test soils) counted.

> **Final (competition closed 2026-11-30).** Private LB **28.95**, rank **270**, with **v2** = v1 plus two fixed
> physical rules for soils outside the training range (clean sands, cobbles). v1, the model as validated (site-grouped
> CV EMD 40.98 against 112.87 for the best constant curve), scored 61.66 on the private LB. The rules were written down
> before submission and never tuned on the leaderboard. Solution writeup: [on Kaggle](https://www.kaggle.com/competitions/soil-grain-size-from-photos/writeups/private-28-95-270th-texture-in-millimetres-and)
> (source [docs/kaggle-writeup.md](docs/kaggle-writeup.md)).

## Contents

- [Approach](#approach)
- [Results](#results)
- [Quick start](#quick-start)
- [Commands](#commands)
- [Validation](#validation)
- [Code](#code)
- [Documentation](#documentation)
- [Rules, licences and data](#rules-licences-and-data)
- [Citation](#citation)

## Approach

```
photo: Motorola or Samsung (training), iPhone (test)
  │  EXIF rotation, first frame, centre 60% of each side (drops the tray frame)
  │  effective px/mm = ppm.csv value x stored size / native size
  ▼
area-resample to a common 4.5 px/mm
  ▼
texture measured in millimetres, on grey standardised per photo:
  difference-of-Gaussians bands 0.25-16 mm, local contrast 1-32 mm, gradients,
  radial power spectrum in cycles/mm, grey-histogram shape
  │  mean over the soil's photos
  ▼
ridge onto the first 3 principal components of logit(curve)  ─┐
per-point median of the 5 most similar training soils        ─┴─ mean of the two curves
  ▼
repair: clip to [0, 100], isotonic regression, 100 at 200 mm  ──►  submission.csv
```

1. **Measure in millimetres.** The host downsampled the training photos but `ppm.csv` lists native resolutions, and
   the test photos are native-resolution files from different phones. Correcting the scale and resampling every
   photo to the same pixels per millimetre makes a 2 mm grain look the same in every photo.
2. **Keep models small.** With 24 labels from 13 sites, a three-component ridge regression and a nearest-neighbour
   median are as much as the data can support.
3. **Valid by construction.** Every curve is projected onto the set Kaggle accepts before it is scored or written.
4. **Validate like the test.** Test soils come from unseen sites and unseen phones, so the main score holds out whole
   sites, and a second score also holds out the camera.

## Results

Mean EMD, lower is better. Every run, including those that did not help, is in
[docs/DESIGN.md](docs/DESIGN.md#4-results).

| Model | One soil out | One site out | Site and camera out |
| :--- | ---: | ---: | ---: |
| Ridge on logit-PCA(3) + kNN median (k 5), averaged | **36.88** | **40.98** | **40.55** |
| kNN per-point median, k 5 | 37.38 | 42.10 | 42.04 |
| Ridge on logit-PCA(3), alpha 30 | 39.65 | 42.72 | 42.70 |
| Per-point median of the training curves | 97.25 | 112.87 | 118.43 |

| Submission | Model | Site CV | Public LB (3 soils) | Private LB (7 soils) |
| :--- | :--- | ---: | ---: | ---: |
| v1, 2026-11-24 | ridge + kNN blend | 40.98 | 51.68 | 61.66 |
| v2, 2026-11-25 | v1 + fixed physical rules (`apply-priors`) | 51.38 on training soils (silty; expected cost of the bet) | 32.42 | 28.95 |

Tried and not adopted (details in DESIGN.md): colour features, JPEG degradation of test photos, morphological
granulometry (its signal does not transfer from training to test photos), frozen DINOv2 embeddings alone or
blended, site-balanced training (`--balance`), GLCM and LBP texture, and fine-tuned MobileNetV3 and ConvNeXt-T on
Kaggle GPU (`scripts/cnn/`), alone or blended with v1.

![Gain of each tried idea over v1](docs/figures/gains_vs_v1.png)

Public notebooks report the public leaderboard order running close to the reverse of honest CV.

## Quick start

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), the [Kaggle CLI](https://github.com/Kaggle/kaggle-api)
with the competition rules accepted, and about 1 GB of free disk.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt

kaggle competitions download soil-grain-size-from-photos -p data/raw
(cd data/raw && unzip -o *.zip && rm *.zip)

.venv/bin/python -m soilgsd inventory      # cameras, effective px/mm, site groups
.venv/bin/python -m soilgsd features       # about 2 min with 4 workers; cached in data/cache
.venv/bin/python -m soilgsd evaluate --model ridge+knn --param alpha=30 --name blend
.venv/bin/python -m soilgsd predict  --model ridge+knn --param alpha=30 --out submissions/v1_ridge_knn.csv
```

`SOILGSD_DATA` and `SOILGSD_CACHE` move the data and cache folders. `scripts/reproduce.sh` rebuilds both final
submissions from scratch and checks them against the files submitted to Kaggle (about 6 minutes).

## Commands

Run as `.venv/bin/python -m soilgsd <command>`; `--help` lists each command's options.

| Command | What it does |
| :--- | :--- |
| `inventory` | Photos per camera and split, stored size, effective px/mm, site groups |
| `features [--features NAME ...]` | Compute and cache per-photo features |
| `evaluate [model options] [--schemes ...] [--name N]` | Cross-validate; `--name` saves `runs/N.json` |
| `compare runs/A.json runs/B.json` | Paired site-group bootstrap per scheme, and the adoption decision |
| `predict [model options] --out PATH` | Fit on every training soil; write and check a submission |
| `blend-runs RUN ... [--weights W ...] [--name N]` | Average saved runs' held-out curves at fixed weights and score the blend |
| `blend-submissions FILE ... [--weights W ...] --out PATH` | Average submission files into a new, checked submission |
| `apply-priors BASE.csv --out PATH` | Apply the fixed clean-sand and coarse-shift rules (`soilgsd/domain/priors.py`) to a submission |
| `check-submission PATH` | Apply Kaggle's rejection rules; exit status 1 if the file would be rejected |

Model options: `--features` (`texture`, `texture-colour`, `texture-q75`, `granulometry`, `granulometry-coarse`,
`dinov2`; several are concatenated), `--model`
(`median`, `knn`, `ridge`, `ridge+knn`), `--param name=value` (repeatable), `--unit sample|photo`,
`--aggregate median|mean`, `--balance` (weight training soils by site). Invalid input or options end with a one-line message and exit status 2.

## Validation

- **Three schemes.** `loso` holds out one soil at a time. `site` holds out one site group at a time (same letter
  prefix, ids at most 12 apart: 13 groups); this is the main score, because every test soil comes from an unseen
  site and soils from one site are near-twins. `camera` additionally trains on one phone's photos and predicts from
  the other's, as a stand-in for the iPhone test photos.
- **Adoption rule.** A change is adopted when the 95% bootstrap interval of its `site` gain, resampling whole site
  groups, lies above zero, and its mean `camera` gain is not negative. With 13 groups, only gains of roughly 2 EMD
  or more can pass.
- **Leaderboard.** The public leaderboard is 3 fixed soils and heavily probed by other teams; it is a sanity check,
  not a selection criterion.

## Code

Clean architecture: dependencies point inwards only, and `tests/test_architecture.py` enforces it.

```
soilgsd/
  domain/        support points, metric, curve repair, cameras, file names, site groups, errors (numpy only)
  application/   ports and validated containers, fitting and prediction, cross-validation, bootstrap comparison
  adapters/      file reading, photo scaling, texture features, feature cache, models, submission files
  interfaces/    command-line interface: the only place adapters are wired together
tests/           pytest, mirroring the package; tests marked `data` skip when data/raw is absent
docs/            rules and host rulings, data facts, architecture, design log, submission guide
```

Errors raised on purpose derive from `SoilGsdError` (`DataError`, `ConfigurationError`, `NotFittedError`).
Caches and submission files are written atomically. Checks to run before every commit:

```bash
.venv/bin/python -m pytest              # 66 tests (includes every CLI command end to end)
.venv/bin/ruff check soilgsd tests
.venv/bin/mypy                          # strict
```

## Documentation

| File | Contents |
| :--- | :--- |
| [docs/COMPETITION.md](docs/COMPETITION.md) | Task, metric, limits, host rulings (including what is ineligible) |
| [docs/DATA.md](docs/DATA.md) | Measured facts: cameras, scale, file names, labels, test soils |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Layers, data flow, how to add feature extractors and models |
| [docs/DESIGN.md](docs/DESIGN.md) | Decisions, every result, findings, next ideas |
| [docs/SUBMISSION.md](docs/SUBMISSION.md) | How a submission is made and recorded |
| [docs/METHOD.md](docs/METHOD.md) | Method description for the host (prize obligations): pipeline, parameters, reproduction |
| [docs/kaggle-writeup.md](docs/kaggle-writeup.md) | Kaggle solution writeup; figures from `scripts/writeup/make_figures.py` |

## Rules, licences and data

- **Code:** MIT.
- **Competition data:** for the competition and non-commercial research only. It is not in this repository; download
  it from Kaggle.
- **Host rulings:** this entry uses no values from the published GRAI2/GRAI3 sieve curves, no other published
  laboratory results for the test soils, and not the GRAI3 model or demo. The host has ruled that entries using any
  of these are ineligible for prizes.
- **Public notebooks:** read for ideas only and credited in `docs/DESIGN.md`; none of their code is included.

## Citation

Solution writeup on Kaggle, DOI [10.34740/KAGGLE/W/129472](https://doi.org/10.34740/kaggle/w/129472):

```bibtex
@article{mukharbek_organokov_2026,
  title     = {Private 28.95 (270th): texture in millimetres and two fixed physical rules},
  url       = {https://www.kaggle.com/w/129472},
  DOI       = {10.34740/KAGGLE/W/129472},
  journal   = {Kaggle},
  publisher = {Kaggle},
  author    = {Mukharbek Organokov},
  year      = {2026}
}
```

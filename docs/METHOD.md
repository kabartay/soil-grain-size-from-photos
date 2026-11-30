# Method description

Entry to *Predicting Soil Grain Size Distributions from Images* (BOKU University Vienna, GRID project). This document
describes how both final submissions are produced, as the winner's obligations ask: preprocessing, features, model,
training, parameters, environment and how to reproduce the files exactly.

## Data used

Only the competition files: the 24 training soils' labels and photos, the 10 test soils' photos, and `ppm_updated.csv`.
No external data, no pretrained models and no published laboratory results for any soil were used. In particular,
nothing from the GRAI2/GRAI3 publications, model or demo was used.

## Pipeline

```
photo ─► EXIF rotation, first frame, centre 60% of each side
      ─► resample (area averaging) to 4.5 pixels per millimetre
      ─► 29 texture features measured in millimetres
      ─► mean over the soil's photos
      ─► v1: ridge on 3 principal components of logit(curve)  +  per-point median of 5 nearest soils, averaged
      ─► projection onto valid curves (clip to [0, 100], isotonic regression, 100 at 200 mm)
      ─► v2: v1 followed by two fixed physical rules
```

### 1. Common physical scale

The training photos were stored downsampled (Motorola Edge 4000 → 1600 px, Samsung A52 9248 → 1599 px), while
`ppm_updated.csv` gives pixels per millimetre at native resolution. The effective scale of each photo is therefore

    effective ppm = ppm (csv) × stored long side / native long side

which gives 4.60 (Motorola Edge), 4.55 (Samsung A52), 12.46 (Motorola Edge 60 Fusion, H374 only), 13.94 (iPhone 14)
and 19.52 px/mm (iPhone 16). Every photo is rotated by its EXIF tag, reduced to its first frame, cropped to the
central 60% of each side (removing the tray frame and lamp) and resampled with area averaging (PIL `BOX`) to
4.5 px/mm. A 2 mm grain then covers 9 pixels on every camera.

### 2. Features (29 per photo)

The photo is converted to grey (Rec. 601 luma) and standardised to zero mean and unit variance, which removes
exposure and white balance. All scales are in millimetres (converted at 4.5 px/mm):

| Group | Definition | Count |
| :--- | :--- | ---: |
| Difference-of-Gaussians bands | log standard deviation of the difference between consecutive Gaussian blurs; σ = 0.25, 0.5, 1, 2, 4, 8, 16 mm (first band: image minus the 0.25 mm blur) | 7 |
| Local contrast | log mean local standard deviation in square windows of 1, 2, 4, 8, 16, 32 mm | 6 |
| Gradients | log of σ × mean Gaussian gradient magnitude, σ = 0.5 to 16 mm | 6 |
| Radial power spectrum | log share of Hann-windowed spectral power in bands with edges 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2.25 cycles/mm | 6 |
| Grey histogram | skewness, log kurtosis, share below −1.5 sd, share above +1.5 sd | 4 |

A soil's feature vector is the mean over its photos.

### 3. Model (v1)

Targets are the first ten curve points (the 200 mm point is always 100), as fractions clipped to [0.005, 0.995] and
transformed with the logit. Two models are fitted on the 24 soils and their curves averaged with equal weight:

- **Ridge regression on curve components.** Principal component analysis of the logit curves (3 components); features
  standardised; ridge regression (α = 30) from features to component scores; prediction = inverse PCA, inverse logit.
- **Nearest-neighbour median.** Features standardised; the 5 nearest training soils (Euclidean distance); prediction =
  the median of their curves at each support point. The per-point median minimises the metric's absolute error.

The average is projected onto valid curves: values clipped to [0, 100], made non-decreasing by isotonic regression
(pool adjacent violators), and the 200 mm point set to 100. There is no iterative training, loss function or random
seed: ridge, PCA and the median are closed-form, so the result is deterministic.

### 4. Physical rules (v2)

Validation cannot test two situations in the test set, so v2 applies two rules that were fixed before they were
submitted and were never tuned on the leaderboard (`soilgsd/domain/priors.py`):

1. **Clean sands.** At 4.5 px/mm a silt and a clean fine sand look the same. Of the 11 training soils with at least
   90% passing 2 mm, only H616 has less than 10% fines (the others have 35-90%), so the model gives sands silty fines. For a soil the model predicts to be sand-dominated, the share finer than 0.063 mm is set to 5% (finer
   points scaled in proportion) and the 0.2 mm point to the mean of the 0.063 mm and 0.63 mm points. The rule is blended
   in with weight w = clip((F(2 mm) − 80) / 15, 0, 1), using v1's predicted share passing 2 mm.
2. **Coarse shift.** For a soil predicted to have less than 50% passing 2 mm, a visible median grain size is measured
   from morphological openings of its photos (sizes 2 to 63 mm, illumination flattened with a 40 mm Gaussian). If it
   exceeds the largest value among the training soils (4.45 mm), the whole curve is shifted to larger diameters by
   that ratio: F_new(x) = F(x / ratio). Within the training range nothing changes.

## Validation

All choices were made on cross-validation, scored with a local copy of the competition metric:

- leave one soil out (24 folds);
- leave one site out (13 groups of laboratory numbers with the same letter and gaps of at most 12), the primary score,
  because every test soil comes from a site absent from training;
- leave one site out and train on one phone's photos only, predicting the other phone's.

| Submission | Leave one soil out | Leave one site out | Site and camera out | Public leaderboard (3 soils) | Private leaderboard (7 soils) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| v1 | 36.88 | 40.98 | 40.55 | 51.68 | 61.66 |
| v2 | (rules not testable on training soils) | | | 32.42 | 28.95 |

A change was adopted only if the 95% bootstrap interval of its gain (resampling whole sites) lay above zero and the
cross-camera score did not get worse. Variants that failed this rule (colour features, granulometry features, frozen
DINOv2 embeddings, site-balanced training, feature subsets) are documented in `docs/DESIGN.md`.

## Environment and reproduction

- Python 3.12; numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.1, pillow 13.0.0 (`requirements.txt`; all BSD or MIT-style
  licences). CPU only; no GPU is used.
- Code licence: MIT.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt -e .
kaggle competitions download soil-grain-size-from-photos -p data/raw && (cd data/raw && unzip -o *.zip)
scripts/reproduce.sh
```

`scripts/reproduce.sh` rebuilds both submissions from the competition files with an empty cache and checks them against
the SHA-256 of the files submitted to Kaggle. On 2026-11-25 it reproduced both byte for byte in 5 min 48 s on a
shared laptop CPU (4 worker processes). Equivalent commands:

```bash
.venv/bin/python -m soilgsd predict --model ridge+knn --param alpha=30 --out v1_ridge_knn.csv
.venv/bin/python -m soilgsd apply-priors v1_ridge_knn.csv --out v2_v1_priors.csv
```

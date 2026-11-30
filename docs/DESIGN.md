# Design log

Every decision and measured number, failures included. Rules and host rulings live in
[COMPETITION.md](COMPETITION.md), data facts in [DATA.md](DATA.md), code layout in [ARCHITECTURE.md](ARCHITECTURE.md).

## 1. Problem

24 training soils (127 photos, Motorola Edge / Samsung A52, plus H374 on a Motorola Edge 60 Fusion) and 10 test
soils (35 photos, iPhone 14 / 16 only) from 5 sites not seen in training. Predict 11-point grading curves; score is the
mean log-weighted EMD (half the absolute error summed over the first ten points). Only the private leaderboard
(7 soils) counts. Main difficulties, in order:

1. **Tiny data.** 24 labels, 13 site groups. Any CV gain below about 2 EMD is noise (see section 4).
2. **Camera and scale shift.** Training photos were downsampled by the host to about 4.6 px/mm; test photos are
   native iPhone files at 14-20 px/mm. Features must be measured in millimetres on a common scale.
3. **Soil-type shift.** The training set is mostly gravelly and silty; at least five test soils look like sands, and
   Muenster and Testfeld Lidl WHV look coarser than most training soils. Only H616 in training is a clean sand.
4. **Unresolved fines.** At 4.5 px/mm grains under about 0.5 mm are invisible, yet half the metric's weight sits on
   the five points at or below 0.2 mm.

## 2. Plan

| Step | Status |
|---|---|
| Metric replica, repair, submission checker, file parsing, three CV schemes, adoption rule | done 2026-11-24 |
| Physical-scale texture features (DoG, local std, gradients, spectrum, grey histogram shape) | done 2026-11-24 |
| Baselines: median curve, ridge on logit-PCA, kNN median, blend | done 2026-11-24 |
| First submission `submissions/v1_ridge_knn.csv` | public LB 51.68 (2026-11-24) |
| Pretrained-backbone features (DINOv2) on 4.5 px/mm tiles | done 2026-11-25: no gain |
| Coarse-tail measurement (morphological granulometry) | done 2026-11-25: does not transfer to test photos |
| Sand handling: route by predicted passing at 2 mm; fines prior for clean sands | idea |
| External labelled data | LUH sets unsuitable; ETS Montreal (CC BY 4.0) not downloadable on 2026-11-25. **Check FRDR again on 2026-11-26/27** (owner agreed; 2026-11-26 12:07: FRDR unreachable, connection timed out from the Mac and refused from the fetch tool while doi.org still redirects to it; 2026-11-26 20:45: reachable again but still "No files uploaded ... currently being backed up", only a whole-dataset Globus route, licence CC BY 4.0 confirmed; 2026-11-27 10:07: unchanged, "No files uploaded ... currently being backed up", Globus only; 2026-11-28 10:07 (cut-off): unchanged. **Dropped:** no v3; v1 + v2 stay the final picks): if the PSD table downloads on its own, v3 = v2 with data-driven clean-sand 0.2 / 0.63 mm points, shown to the owner before any upload; v3 replaces v2 only if re-selected before the deadline |

## 3. Decisions

| Date | Decision | Why | Evidence |
|---|---|---|---|
| 2026-11-24 | Metric uses left endpoints over the first ten points | Formula image on the Evaluation page | `refs/pages/emd_formula.png`; `tests/domain/test_grid_metric.py` |
| 2026-11-24 | Effective ppm = csv ppm x stored long side / native long side; common scale 4.5 px/mm, area (BOX) downsampling | Training photos are downsampled, csv ppm is native | DATA.md; contact sheets |
| 2026-11-24 | Centre crop 60% per side | Tray frame and lamp at the edges | full-photo contact sheet |
| 2026-11-24 | Grey standardised per photo; colour opt-in only | Test cameras differ; public notebooks report colour-only camera-shift EMD 85-113 | `refs/notebooks/soil-grain-size-what-validates-and-what-doesn-t` |
| 2026-11-24 | Repair = clip + unweighted isotonic regression + 100 at 200 mm | Valid by construction; isotonic beat cummax by about 10 EMD in a public comparison (mostly H374) | `refs/notebooks/soil-cdf-fix-controlled-repair-comparison` |
| 2026-11-24 | Site groups: same letter, id gap at most 12 (13 groups); `site` is the primary CV | Test soils are all from unseen sites; H366-H374 are near-identical | DATA.md |
| 2026-11-24 | Adoption: site-group bootstrap CI of the gain above 0 on `site`, `camera` not worse | Soils of one site are not independent | `soilgsd.application.validation.compare` |
| 2026-11-24 | Nothing from the GRAI2/GRAI3 papers, model or demo, and no published lab results for HPC soils | Host: ineligible for prizes | discussion 747242 |
| 2026-11-24 | No openspec here (unlike CASMI/Santa) | Six days to the deadline; DESIGN.md is the single log | owner may override |
| 2026-11-25 | Hardened codebase: typed error hierarchy, enums for options, validated containers, `BaseCurveModel`, atomic writes, mypy strict | Owner request; fail loudly at the boundary instead of deep in numpy | 50 tests; blend CV reproduced exactly (gain 0.000), v1 CSV identical except LF line endings |
| 2026-11-25 | Adoption rule in code = the documented one (site CI > 0, camera gain >= 0); the extra half-of-groups condition removed | Code and docs disagreed | `adoption()` |
| 2026-11-25 | Second final pick = v1 + fixed physical rules (`soilgsd/domain/priors.py`, `apply-priors`): clean-sand rule (fines 5%, 0.2 mm at the 0.063/0.63 mean) weighted by predicted passing 2 mm (0 at 80%, 1 at 95%); for predicted passing 2 mm under 50%, shift the curve coarser by visible d50 / training maximum (4.45 mm) | The better of two picks counts, and the sands are the dominant unknown (public pipelines 5-25% fines vs v1 33-45%); rules fixed before any submission with them, not tuned on the leaderboard | owner, 2026-11-25; training cost measured, not used for tuning (below) |

## 4. Results

Mean EMD (lower is better). `loso` = leave one soil out (24 folds), `site` = leave one site group out (13),
`camera` = site group out and trained on the other camera's photos only (45 soil-camera units). Features `texture`
(29 per photo) unless stated; unit `sample` (mean feature vector per soil) unless stated.

| Date | Run (`runs/<name>.json`) | Model | loso | site | camera | Notes |
|---|---|---|---|---|---|---|
| 2026-11-24 | b0_median | per-point median curve | 97.25 | 112.87 | 118.43 | constant; public notebooks report 89-90 for the mean curve |
| 2026-11-24 | b0_ridge | ridge logit-PCA(3), alpha 10 | 41.08 | 45.89 | 47.70 | worst H038, H037, H405 |
| 2026-11-24 | r_a3 | same, alpha 3 | 43.50 | 50.97 | 55.66 | |
| 2026-11-24 | r_a30 | same, alpha 30 | 39.65 | 42.72 | 42.70 | **adopted over alpha 10**: site gain +3.17, CI [+1.30, +5.13], 9/13 groups; camera +5.00, CI [+2.95, +6.96] |
| 2026-11-24 | r_a100 | same, alpha 100 | 39.48 | 42.46 | 43.15 | flat around 30-100 |
| 2026-11-24 | r_k2 / r_k4 | alpha 30, 2 / 4 PCs | 39.69 / 39.79 | 42.99 / 42.48 | 41.36 / 42.44 | no difference from 3 PCs |
| 2026-11-24 | r_photo | alpha 30, photo rows, median aggregation | 37.78 | 41.40 | 48.00 | better within camera, worse across cameras: not adopted |
| 2026-11-24 | b0_knn / knn3 / knn7 | kNN per-point median, k 5 / 3 / 7 | 37.38 / 36.74 / 42.92 | 42.10 / 39.62 / 49.63 | 42.04 / 42.70 / 48.96 | |
| 2026-11-24 | knn5_photo | kNN k 5, photo rows | 45.63 | 50.13 | 44.55 | worse |
| 2026-11-24 | blend | mean of ridge alpha 30 and kNN k 5 | 36.88 | 40.98 | 40.55 | best on site and camera, but vs r_a30: site +1.74, CI [-4.12, +7.69]: **not significant**; kept as the v1 candidate because it is never worse |
| 2026-11-24 | blend_texture-colour | blend, texture + 4 chromaticity features | 35.96 | 40.70 | 40.50 | vs blend: site +0.29, CI [-2.56, +1.99], 11/13 groups; camera +0.05: not adopted (training cameras only; the iPhone colour shift is untested) |
| 2026-11-24 | blend_texture-q75 | blend, test and H374 photos JPEG q75 after downsampling | 36.97 | 41.05 | 40.54 | CV changes only through H374, so CV cannot judge it; test predictions to be compared before use |
| 2026-11-25 | blend_refactor | blend after the hardening refactor | 36.88 | 40.98 | 40.55 | identical to `blend` (gain 0.000): refactor verified |
| 2026-11-25 | g_ridge / g_knn / g_blend | granulometry alone (19 features: bright and dark pattern spectra 0.63-63 mm) | 46.87 / 40.61 / 41.60 | 48.82 / 45.13 / 44.98 | 50.82 / 58.88 / 52.28 | worse than texture and camera-sensitive |
| 2026-11-25 | tg_blend / tg_blend_a100 | blend on texture + granulometry, alpha 30 / 100 | 37.76 / 37.39 | 42.02 / 41.39 | 43.23 / 42.26 | worse than texture alone |
| 2026-11-25 | gc_ridge | coarse granulometry (2-63 mm, lighting flattened at 40 mm) alone | 43.55 | 45.56 | 49.79 | |
| 2026-11-25 | tgc_blend_a100 | blend on texture + coarse granulometry, alpha 100 | 36.07 | 40.01 | 41.41 | vs blend: site +0.97, CI [-4.23, +5.01]; camera -0.86: **not adopted**; test predictions move Muenster and Audorfring *finer* (see findings) |
| 2026-11-25 | d_ridge_a100 / a300 / a1000 / a3000 | DINOv2 ViT-S/14, grey 224 px tiles (50 mm), mean embedding, ridge | 44.32 / 40.94 / 41.23 / 51.03 | 47.79 / 45.33 / 47.10 / 58.47 | 49.52 / 45.78 / 47.82 / 59.63 | matches the public report (LOSO 40.9); weaker than texture |
| 2026-11-25 | d_knn / d_knn3 / d_blend_a1000 | DINOv2, kNN k 5 / 3, blend | 39.64 / 39.35 / 39.03 | 44.65 / 44.01 / 44.23 | 43.93 / 47.29 / 44.12 | |
| 2026-11-25 | bx_* (`blend-runs`) | texture blend + DINOv2 run, curve average 1:1 and 2:1 | 36.84-37.97 | 41.31-42.07 | 40.66-41.94 | every mix at or above 40.98 on site: **not adopted** |
| 2026-11-25 | blend_nobal | blend after adding `--balance` (flag off) | 36.88 | 40.98 | 40.55 | identical to `blend`: the new code path is inert when off |
| 2026-11-25 | bal_blend / bal_blend_p05 | blend, site-balanced: ridge weights 1/n_site (power 1 / 0.5), kNN at most 1 neighbour per site | 39.34 / 39.06 | 42.92 / 42.84 | 48.37 / 48.15 | vs blend: camera -7.8, CI [-13.0, -1.1]: **significantly worse** |
| 2026-11-25 | bal_blend_cap2 | same, at most 2 neighbours per site | 38.04 | 41.52 | 40.80 | site -0.54, CI [-3.19, +1.89]: not adopted |
| 2026-11-25 | bal_ridge / bal_knn / bal_knn_cap2 | balanced ridge alpha 30 / kNN cap 1 / kNN cap 2 | 40.31 / 40.82 / 38.69 | 42.81 / 45.28 / 42.86 | 43.52 / 58.24 / 42.13 | ridge unchanged (site -0.09); kNN cap 1 camera -16.2, CI [-26.4, -4.5] |
| 2026-11-25 | blend + priors (`scripts/experiments/priors_on_training.py`) | v1 held-out curves after the fixed rules | | 51.38 | 52.01 | the expected cost on silty training soils (site -10.4, CI [-29.1, +1.1]): F827, H126, H549, H668, G190, H493 lose 40-55 each; the one clean sand H616 gains 68.4 -> 7.5, cobble soils H038/H037 gain 34/22. A bet against the training distribution, by design |
| 2026-11-25 | abl_texture-std-grad / -std / -dog-std-grad / -std-grad-shape / -dog-std | v1 model on texture feature-group subsets (`TextureFeatures.groups`) | 36.42 / 39.30 / 35.92 / 38.38 / 40.01 | 39.38 / 42.53 / 39.57 / 42.36 / 43.32 | 48.78 / 53.88 / 42.10 / 40.26 / 39.87 | best site (std+grad) +1.60, CI [-0.76, +5.29] but camera -8.23; dog+std+grad site +1.41, camera -1.55: **not adopted**; the full vector stays |
| 2026-11-28 | cooc_tc / cooc_tg / cooc_tl / cooc_c | v1 model on texture + GLCM and LBP (`cooc`, 40 features) / texture + GLCM (20) / texture + LBP (20) / GLCM and LBP alone | 39.90 / 39.04 / 36.39 / 40.99 | 44.33 / 42.75 / 41.00 / 45.11 | 46.43 / 48.51 / 42.35 / 54.38 | best (texture + LBP) vs blend: site -0.01, CI [-2.00, +3.85]; camera -1.80: **not adopted**; GLCM is camera-sensitive |
| 2026-11-28 | cnn_mnv3_grey / cnn_cnxt_grey | fine-tuned ImageNet CNN on Kaggle GPU (`scripts/cnn/train_cnn.py`): MobileNetV3-Small (seeds 0, 1) / ConvNeXt-Tiny (seed 0), grey 256 px views at 4.5 px/mm, mean embedding over views and photos, 11-way softmax head trained on the metric, BN frozen, last 3 stages tuned | | 47.68 / 49.34 | 50.18 / 54.53 | vs blend: site -6.70, CI [-14.55, -1.50] / -8.36, CI [-20.15, -1.35]: **significantly worse**; 3 of 13 sites better |
| 2026-11-28 | cnn_mnv3_blend_v1 / cnn_cnxt_blend_v1 | blend and the CNN above, equal weights | | 43.33 / 44.17 | 44.03 / 45.98 | site -2.34, CI [-6.21, +0.33] / -3.18, CI [-8.72, +0.14]; camera -3.48 / -5.43: **not adopted** |

Reference: public notebooks report honest CV of about 37-38 (leave one soil out) and 39-41 (site-grouped); the
best eligible public pipeline reaches public LB 20.7 on 3 soils (`refs/notebooks/soil-psd-physics-not-deep-learning`).

## 5. Submissions

| Date | File | Config | sha | site CV | Public LB (3 soils) | Private LB (7 soils) |
|---|---|---|---|---|---|---|
| 2026-11-24 | `submissions/v1_ridge_knn.csv` | `--model ridge+knn --param alpha=30` | 374aff4 | 40.98 | 51.68 | 61.66 |
| 2026-11-25 | `submissions/v2_v1_priors.csv` | `apply-priors submissions/v1_ridge_knn.csv` | cc357c0 | (51.38 on training, see results) | 32.42 | **28.95** |

Final picks selected on Kaggle by the owner on 2026-11-25: v1 and v2. Competition closed 2026-11-30 11:00 UTC.
Private scores (read 2026-11-30 19:03 UTC from `kaggle competitions submissions`): v2 **28.95**, v1 61.66; the
better pick, v2, counts. The fixed physical rules carried over from the public to the private soils: v2 beats v1 by
32.7 on the 7 private soils (19.3 on the 3 public ones). Private LB rank **270** (owner, from the Kaggle page); public rank at close 284 of
1071 teams. Not in the top 3, so no method delivery is due.
Solution writeup drafted 2026-11-30 in `docs/kaggle-writeup.md` (figures from `scripts/writeup/make_figures.py`, gains
in `docs/figures/gains_vs_v1.csv`); published on Kaggle 2026-11-30:
https://www.kaggle.com/competitions/soil-grain-size-from-photos/writeups/private-28-95-270th-texture-in-millimetres-and
(DOI 10.34740/KAGGLE/W/129472).

## 6. Findings

- 2026-11-24: v1 test predictions: the sands (Airbus, Kleinkummerfeld) get 90-98% passing 2 mm, as expected. Muenster
  gets a flat 18.2% from 0.063 to 0.63 mm: the isotonic repair is flattening a non-monotone raw curve, a sign that it
  lies outside the training range. Audorfring gets 89.8% passing 2 mm although its photos show many 5-15 mm stones:
  probably too fine. Both are candidates for the coarse-tail measurement step.
- 2026-11-24: the worst soils in every scheme are H037 and H038 (fine matrix with gravel and cobbles; H038 is one of
  only two soils with material above 63 mm), then H405 and H516.
- 2026-11-24: public notebooks (read as text, 12 of them; summary in this section) agree that the public LB order is
  close to the reverse of CV order, that frozen DINOv2 alone is no better than texture (LOSO 40.9), that colour
  features fail across phones, and that the gains that held on public LB came from out-of-range handling
  (cobble anchor for Muenster) and native-resolution grain measurement on test photos.

- 2026-11-24: v1 public LB 51.68 against site CV 40.98. The strongest public notebook went from 51 to 25.6 on public LB
  with a cobble anchor for Muenster alone, so Muenster is probably one of the 3 public soils and our flat Muenster
  curve (above) likely dominates this score. Three soils say little about the private 7.

- 2026-11-25: **granulometry does not transfer to the test photos.** On training soils the visible-grain d50 tracks the
  coarse points (Spearman -0.69 with F(2 mm), -0.61 with F(20 mm); `scripts/experiments/coarse_quantiles.py`), and
  Muenster's spectrum peaks at 35 mm, far coarser than any training soil. But the test *sands* (Airbus,
  Kleinkummerfeld) get visible d84 of 19-26 mm, coarser than training gravels, and granulometry features shift by a
  median 0.99 training sd between training and test photos, against 0.43 for texture
  (`scripts/experiments/feature_shift.py`). Likely causes: surface relief on the sand trays and different sharpness of
  our downsampling versus the host's. Used in a model, it moved Muenster and Audorfring finer, not coarser.
- 2026-11-25: texture's largest train-test shifts are the grey-histogram tails (dark tail -2.0 sd, bright tail +1.9 sd):
  lighter soils with fewer shadows, consistent with the sandy test soils rather than a pipeline artefact; finest-scale
  sharpness differs by phone (iPhone 14 lowest, iPhone 16 highest), not by split.
- 2026-11-25: frozen DINOv2 (grey tiles, Apache-2.0 weights) adds nothing to texture at any fixed blend weight.

- 2026-11-25: **site balancing hurts.** Down-weighting the six-soil site (H366-H374) changes ridge by nothing and
  makes kNN much worse, above all across cameras: the near-identical soils are useful neighbours, not redundancy
  (consistent with near-twins crossing site groups, DATA.md). The `--balance` option stays, off by default.

- 2026-11-25: **the sands are the big disagreement, not Muenster.** Against the per-point median of 10 public
  notebook submissions (`scripts/experiments/public_outputs.py`; GRAI3 demo output deliberately not fetched), v1
  differs by 27-59 EMD on each of the seven Airbus and Kleinkummerfeld soils: v1 gives 33-45% fines and 70-85% passing
  0.2 mm, the public median 12-24% fines and 35-55%. Consensus is not truth (several notebooks share a hand-set
  clean-sand fines rule), but the cause on our side is clear: in texture space every test soil is 4-10 units from its
  nearest training soil (training soils: median 1.9; Muenster 20), and the sands' nearest neighbours are silty soils
  (28-74% fines). Only H616 is a clean sand.
- 2026-11-25: **physical limit and an asymmetry.** At 4.5 px/mm a 0.2 mm grain is under a pixel, so the training photos
  cannot separate silt from fine sand. The test photos are native (14-20 px/mm; 0.2 mm = 3-4 px), so the sand range
  is measurable on them, but no training label exists at that resolution except H374 (12.5 px/mm). Any use must be a
  physical measurement (grain sizes in millimetres), not a learned mapping.

- 2026-11-25: **second public-notebook review** (10 notebooks pulled as text, run logs fetched; nothing executed;
  GRAI3 demo output not fetched). No notebook reports an honest site-grouped or cross-camera CV below about 39:
  Fourier-spectrum control (same family as ours) LOSO 37.98 / site 39.41 / cross-camera 41.31, spectrum PCs worse
  across cameras; Hough-geometry pipeline LOSO 37.07 / 15-location 39.46 (public 44.31); MobileNet "soil-arena" OOF
  33.6-36.5 on 4 non-site-grouped folds with the epoch picked on the validation fold (optimistic). Our 40.98 site
  CV is at that frontier. The public gains (to 20-26) all come from test-specific priors that CV cannot check:
  Muenster cobble step 57.45 -> 36.19 (SAM stone areas on native test photos, calibrated on H374 alone),
  clean-sand fines prior 66.0 -> 57.1, 0.2 mm log-interpolation 46.2 -> 43.8, native-resolution grain measurement
  57.1 -> 55.0 (resolution-sensitive: one soil's 0.63 mm share is 24.2% at full and 2.5% at 0.7x scale). Pipelines
  disagree most on the sands' 0.063 mm point: Hough 41-51% (like v1), SAM 15-25%, fines notebook 5-25%, kNN 5%.
  Flags: one notebook blends other authors' outputs with weights tuned on public LB; two hard-code test-photo
  measurements as constants; the GRAI3 demo notebook drives the ineligible model.

- 2026-11-25: v2 public LB **32.42** against v1 51.68 (3 public soils; Muenster is very likely one of them). The
  rules were fixed before this submission and stay fixed; the public score is not used to adjust them. It supports the
  direction of the bet (coarser Muenster and/or clean sands) but cannot say which rule carried the gain or how the 7
  private soils behave.

- 2026-11-25: **sand gradation from the full-resolution photos fails its checks** (`scripts/experiments/sand_gradation.py`).
  Bright pattern spectra at 0.25-2 mm after a 3 mm high-pass give almost the same relative profile for every soil
  (finer than 0.25 / 0.4 / 0.63 / 1 / 1.6 mm: about 0.12 / 0.30 / 0.51 / 0.69 / 0.91 of the 2 mm share), sands,
  gravels and the cobble soil alike, and moving from 12.4 to 8.0 px/mm shifts the profile (0.05-0.07 at 0.63 mm)
  more than soils differ. It measures the imaging, not the soil; not used. H374's near-match to its label is
  coincidence. v2's fixed 0.2 mm midpoint stays.
- 2026-11-25: the base model is at what the 24 soils support: every variant since v1 (colour, granulometry, DINOv2,
  site balancing, feature-group subsets) fails the adoption rule.

- 2026-11-28: **third public-notebook review** (owner-sent links; text only, nothing executed; the three GRAI3
  notebooks not opened, as their model is ineligible). Four were unchanged since the 2026-11-25 review. New: the
  "soil-arena" MobileNetV3 rounds 11, 13 and 16 (resolution-corrected ppm, flip/rotation duplication, a pinball
  median head) publish no outputs; their notes give OOF 33.3-33.7 on 4 folds that split site groups (H366-H374
  across three folds), so not comparable with our site CV, and report that pretraining on the FRDR ETS data tied
  (33.66 vs 33.70): little was lost by dropping v3. The "Wasserstein-1 dual-scale MIL" notebook (stratified 8-fold,
  not site-grouped, no outputs) lists GLCM, LBP, Lab colour, frozen ConvNeXt/DINOv2 with attention pooling and a
  fine-tuned ConvNeXt. Only GLCM/LBP was untried here and CPU-sized: tested (cooc_* runs), not adopted. A
  fine-tuned CNN was then run on Kaggle GPU with one fixed configuration per backbone and our site and camera CV
  (cnn_* runs): both backbones and both v1 blends fail the adoption rule; with 24 soils the network does not reach
  the texture model on unseen sites. Not tuned further (no budget for honest tuning before the deadline); final
  picks stay v1 + v2.

- 2026-11-25: **external labelled data reviewed (read-only, nothing downloaded).**
  (a) LUH "Deep Granulometry" (DOI 10.25835/61y9peiq) and "Visual Granulometry" (10.25835/etbkk0pb), Coenen et al.:
  concrete aggregate sieved and recombined in the lab, photographed in a measurement vessel (about 2-8 px/mm; a fine
  0-2 mm set at 28.5 um/px), CC BY-NC 3.0. Processed aggregate, not natural soil, and the licence question for prize
  winners is open: not suitable for the sands-fines question.
  (b) ETS Montreal "Photogranulometry dataset" (Plante St-Cyr, Duhaime et al.; DOI 10.20383/103.01316 on FRDR;
  arXiv 2506.17469): 321 natural soils from the Montreal region, sieve and hydrometer PSDs, 12,714 images at
  8192 x 5464 px (about 25 px/mm), thin layer on white trays, moist and dry; CC BY 4.0 on FRDR (the ETS portal footer
  reserves AI-training rights for its own pages, a conflict to clear before use). Not the GRAI data and no HPC soils.
  On 2026-11-25 FRDR showed "No files uploaded ... currently being backed up": not downloadable. Its photos differ
  from ours (spread thin layer vs. packed tray surface); its 321 measured curves could set a data-driven gradation
  prior for clean sands (F(0.2), F(0.63) given fines under 5%) if a PSD table becomes downloadable on its own.
  Re-checked 2026-11-26 (twice), 2026-11-27 (twice) and 2026-11-28 10:07: still no files. Dropped on the agreed
  cut-off day; no external data is used, and the final picks stay v1 + v2.

## 7. Ideas not yet tried

- Pretrained backbone embeddings on 4.5 px/mm tiles, blended with texture (one public notebook: 50/50 blend gave
  location-grouped 39.2).
- Coarser common scale (about 1.4 px/mm) to reduce camera sensitivity (one notebook: camera-shift CV 42 -> 35).
- Train-like degradation of test photos (downsample + JPEG q75) before features: `texture-q75` extractor.
- Stone-size measurement (watershed / threshold on the native-resolution test photos) for the 2-63 mm points.
- Monotone output in class-fraction space (`grid.to_fractions`) instead of logit-PCA.

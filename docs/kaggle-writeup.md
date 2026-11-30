<!--
Kaggle solution writeup, published 2026-11-30 at
https://www.kaggle.com/competitions/soil-grain-size-from-photos/writeups/private-28-95-270th-texture-in-millimetres-and
(Team tab > Create Solution Writeup); DOI 10.34740/KAGGLE/W/129472.
Title (field, 80 max):     Private 28.95 (270th): texture in millimetres and two fixed physical rules
Subtitle (field, 140 max): Texture measured at a common 4.5 px/mm, a ridge and nearest-neighbour model chosen by held-out site, and rules for soils outside training
Card image:                docs/figures/writeup_card.png (560 x 280); media gallery: writeup_card_wide.png and gains_vs_v1_wide.png (16:9, 1600 x 900)
Tags (2-5):                Computer Vision, Regression, Image, Tabular (pick from the editor's list)
Images below load from the public GitHub repo (public since 2026-11-30). If the editor does not render external
images, upload docs/figures/gains_vs_v1.png with its image button and replace the URL.
Links: the GitHub repo.
-->

## Summary

The final score comes from 29 texture features measured in millimetres and a small curve model. On top of that, two
fixed physical rules handle test soils that lie outside the training set.

- **Private LB 28.95, 270th.** This is v2: v1 plus the rules. v1 alone scored 61.66.
- **Public LB:** v2 32.42, v1 51.68 (3 soils).
- **Site-grouped CV:** v1 **40.98**. This holds out whole sites, as the test set does. The best constant curve scores
  112.87.
- **No external data and no pretrained model** in the final pipeline. Nothing from GRAI2/GRAI3 was used.

The rules were fixed before they were submitted and were never tuned on the leaderboard. On the 7 private soils they
gain 32.7 over v1. On the training soils they cost 10.4 in CV, as expected, because the training set is mostly silty.
What decided this competition was the shift between training and test soils, not the size of the model.

Code, the design log with every run, and a script that rebuilds both submissions byte for byte:
https://github.com/kabartay/soil-grain-size-from-photos

## Validation came first

There are 24 training soils from 13 sites, and every test soil comes from a site that is not in training. Soils from
the same site are near-twins, so leave-one-soil-out flatters any model.

- **Site CV, the main score:** hold out one site group at a time (same letter prefix, laboratory numbers at most 12
  apart: 13 groups).
- **Camera CV:** hold out the site and also train on one phone's photos only, then predict the other phone's. This
  stands in for the iPhone test photos.
- **Adoption rule, fixed in advance:** adopt a change only if the 95% bootstrap interval of its site gain (resampling
  whole sites) lies above 0 and the camera gain is not negative. With 13 groups, only gains of about 2 EMD or more
  can pass.
- **Metric:** a local copy of the competition EMD, with left endpoints over the first ten points on a log-diameter
  axis.
- **Leaderboard:** the public LB (3 soils) was a sanity check, never a selection criterion.

## 1. One physical scale

The host stored the training photos downsampled (Motorola Edge 4000 to 1600 px, Samsung A52 9248 to 1599 px), but
`ppm_updated.csv` gives pixels per millimetre at native resolution. The effective scale is therefore:

    effective ppm = csv ppm x stored long side / native long side

That is 4.60 (Motorola Edge), 4.55 (Samsung A52), 12.46 (Motorola Edge 60 Fusion), 13.94 (iPhone 14) and 19.52 px/mm
(iPhone 16). The test photos are native iPhone files, so without this correction the same grain is 3 to 4 times larger
in test than in training.

Every photo is rotated by its EXIF tag, cropped to the central 60% of each side (to drop the tray frame and lamp) and
area-resampled to **4.5 px/mm**. A 2 mm grain then covers 9 pixels on every camera.

## 2. Features: 29 per photo, all in millimetres

The image is converted to grey and standardised per photo, which removes exposure and white balance. Colour was tested
and did not transfer across cameras.

| Group | Definition | Count |
| :--- | :--- | ---: |
| Difference-of-Gaussians bands | log std of consecutive Gaussian differences, sigma 0.25-16 mm | 7 |
| Local contrast | log mean local std in windows of 1-32 mm | 6 |
| Gradients | log of sigma x mean gradient magnitude, sigma 0.5-16 mm | 6 |
| Radial power spectrum | log share of power in bands 0.02-2.25 cycles/mm | 6 |
| Grey histogram | skewness, log kurtosis, tails beyond +-1.5 sd | 4 |

A soil's features are the mean over its photos.

## 3. Model (v1)

Targets are the first ten curve points, clipped to [0.005, 0.995] and transformed with the logit. Two closed-form
models are averaged with equal weight:

- **Ridge (alpha 30)** from the standardised features to the first 3 principal components of the logit curves.
- **Nearest-neighbour median:** the per-point median of the curves of the 5 most similar training soils. A median is
  the right statistic for an absolute-error metric.

The average is projected onto valid curves: clipped to [0, 100], made non-decreasing by isotonic regression [1], and
set to 100 at 200 mm. There is no random seed, so the result is deterministic.

## 4. Fixed physical rules (v2)

Validation cannot test two things the test photos showed: clean sands and soils coarser than any in training. The
better of the two final picks counts, so the second pick applies two rules written down before submission:

1. **Clean sands.** At 4.5 px/mm a silt and a clean fine sand look the same. Of the 11 training soils with at least
   90% passing 2 mm, only one has less than 10% fines, so the model gives sands silty fines. For a soil predicted to
   be sand-dominated, the rule sets the share finer than 0.063 mm to 5% and the 0.2 mm point to the mean of the 0.063
   and 0.63 mm points. It is blended in with weight clip((F(2 mm) - 80) / 15, 0, 1).
2. **Coarse shift.** For a soil predicted to have less than 50% passing 2 mm, a visible median grain size is measured
   from morphological openings (2-63 mm). If it exceeds the largest training value (4.45 mm), the whole curve is
   shifted to larger diameters by that ratio. Within the training range nothing changes.

On the training soils the rules cost 10.4 in site CV (interval [-29.1, +1.1]): six silty soils lose 40-55 each, while
the one clean sand gains from 68.4 to 7.5 and two cobble soils gain 34 and 22. It was a deliberate bet against the
training distribution, and the private LB paid it back. The leaderboard cannot tell which of the two rules carried
the gain.

## Results

| Submission | Site CV | Camera CV | Public (3 soils) | Private (7 soils) |
| :--- | ---: | ---: | ---: | ---: |
| v1: ridge + kNN median | 40.98 | 40.55 | 51.68 | 61.66 |
| **v2: v1 + fixed rules** | 51.38 on training soils | | 32.42 | **28.95** |

## What did not help

Each idea was scored with the same site and camera CV and compared with v1. None passed the adoption rule.

![Site-CV gain over v1](https://raw.githubusercontent.com/kabartay/soil-grain-size-from-photos/main/docs/figures/gains_vs_v1.png)
*Change in site-CV EMD against v1 (positive is better), with 95% intervals from resampling whole sites. No interval lies
above zero, so nothing was adopted.*

- **Colour (chromaticity) features:** +0.3 on site CV, but only tested across the two training cameras.
- **Morphological granulometry:** worse alone. Added to texture, it moved two coarse test soils finer.
- **Frozen DINOv2 [2] embeddings:** weaker than texture, alone or blended.
- **Site-balanced training:** one neighbour per site was significantly worse across cameras; two per site changed
  nothing.
- **Feature subsets:** better on site CV for some subsets but worse across cameras.
- **GLCM [3] and LBP [4] texture:** no gain, and GLCM is camera-sensitive.
- **Fine-tuned CNNs on Kaggle GPU:** MobileNetV3-Small [5] and ConvNeXt-Tiny [6], with metric loss and site-grouped
  folds. Both did worse than v1 by 6.7 and 8.4. Blending them with v1 still lost 2.3 and 3.2.

With 24 labels, a network trained on photos does not reach a 29-feature texture model on unseen sites. Public
notebooks reporting CV near 33 use folds that split sites.

## Lessons

1. **Distribution shift dominates on tiny data.** CV measures how well a model fits soils like the training soils.
   It cannot measure the soils that are missing from training. Spending the second pick on a physically argued hedge
   was worth more than any CV gain available.
2. **Write the rule down before you look.** The rules were fixed before submission and the public score was not used
   to adjust them. Their private gain is therefore an honest test.
3. **Get the scale right before the model.** Every later step relies on the stored-size correction.

## Data and rulings

- **External data:** none. Only the competition files were used.
- **GRAI2/GRAI3:** following the host's ruling, nothing from the published curves, the model or the demo was used.
- **Public notebooks** were read for ideas, and none of their code is included. Two shaped early decisions: grey
  rather than colour features [7], and isotonic repair [8].

## References

1. R. E. Barlow, D. J. Bartholomew, J. M. Bremner and H. D. Brunk. *Statistical Inference under Order
   Restrictions*. Wiley (1972).
2. M. Oquab et al. DINOv2: Learning Robust Visual Features without Supervision. TMLR (2024).
3. R. M. Haralick, K. Shanmugam and I. Dinstein. Textural Features for Image Classification. *IEEE Trans. SMC* 3
   (1973).
4. T. Ojala, M. Pietikäinen and T. Mäenpää. Multiresolution Gray-Scale and Rotation Invariant Texture Classification
   with Local Binary Patterns. *IEEE TPAMI* 24 (2002).
5. A. Howard et al. Searching for MobileNetV3. ICCV (2019).
6. Z. Liu et al. A ConvNet for the 2020s. CVPR (2022).
7. thunderdizzle. Soil Grain Size: What Validates and What Doesn't. Kaggle notebook (2026).
   https://www.kaggle.com/code/thunderdizzle/soil-grain-size-what-validates-and-what-doesn-t
8. Yang Kuang Ou. Soil CDF Fix: Controlled Repair Comparison. Kaggle notebook (2026).
   https://www.kaggle.com/code/yangkuangou/soil-cdf-fix-controlled-repair-comparison

## How to cite this solution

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

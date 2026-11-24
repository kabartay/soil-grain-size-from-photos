# Competition

[Predicting Soil Grain Size Distributions from Images](https://www.kaggle.com/competitions/soil-grain-size-from-photos/),
a Kaggle Community competition hosted by BOKU University Vienna (Institute of Geotechnical Engineering) for the EU
project GRID (Geotechnical Resilience via Intelligent Design). Pages saved on 2026-11-24 in `refs/pages/`
(gitignored).

## Task

Predict the cumulative grain size distribution (percent of mass finer than each diameter) of a soil sample from
photographs of its surface, at the eleven DIN EN ISO 14688-1 support points:

`0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2, 6.3, 20, 63, 200` mm

Labels come from laboratory sieve and sedimentation analyses, linearly interpolated on log10(d) onto these points.

## Metric

Log-weighted earth mover's distance per sample, averaged over samples; lower is better, range [0, 500]:

    EMD = sum_{i=1..10} |F_i - F^_i| * (log10 x_{i+1} - log10 x_i)

The formula image (`refs/pages/emd_formula.png`) uses the left endpoint of each of the ten intervals, so the
200 mm point never counts. Every weight is about 0.5, so the EMD is half the summed absolute error at the first ten
points. Being an absolute error, the per-point median is the best constant. Local copy: `soilgsd/domain/metric.py`.

Host baseline: equal 9.09% per class (uniform cumulative curve).

## Submission

CSV upload (not a code competition). Header `sample_id,0.002,0.0063,0.02,0.063,0.2,0.63,2,6.3,20,63,200`, one row
per test id, values in [0, 100], non-decreasing, exactly 100 at 200 mm; anything else is rejected.
`check-submission` applies these rules.

## Timeline and limits

| Item | Value |
|---|---|
| Final submission deadline | 2026-11-30 11:00 UTC |
| Submissions | 5 a day; 2 final picks |
| Final score | the better of the two picks on the private leaderboard (host, discussion 759942) |
| Teams | up to 5; mergers allowed |
| Prizes | USD 300 / 150 / 50 |
| Joined | yes (account entered before 2026-11-24) |

## Host rulings (discussions, saved in `refs/discussions/`)

| Date | Ruling | Thread |
|---|---|---|
| 2026-05-27 | Public leaderboard always uses the same 3 of the 10 test soils; private is the other 7. Camera 21 cm above the soil, same lighting; different phones on purpose | 702872 |
| 2026-10-02 | Final ranking on the private leaderboard only (no public share) | 745120 |
| 2026-10-19 | Winners must submit code; it is checked that the code produced the submission | 743097 |
| 2026-10-08 / later | Values digitised from published GRAI2/GRAI3 curves for the test soils: **not eligible**. Predictions from the public GRAI3 model or demo: **not eligible**. Such entries stay on the leaderboard but are excluded from prizes | 747242 |
| 2026-10-08 | Recommended instead: external training data (allowed if public and free). Open question from a participant: whether CC BY-NC data (Leibniz University Hannover "Deep Granulometry", DOI 10.25835/61y9peiq; "Visual Granulometry", DOI 10.25835/etbkk0pb) is acceptable for a prize-winning solution; unanswered as of 2026-11-24 | 747242 |
| 2026-10-08 | Sample preparation and photography follow Soranzo et al. (2025), "Convolutional neural network prediction of the particle size distribution of soil from close-range images", Soils and Foundations | 747141 |
| 2026-05 | H031 removed (no soil left); H374 re-photographed with a Motorola Edge 60 Fusion, removed for a check, and is back in `Training_labels_updated.csv` | 702039 |

Why the public leaderboard shows scores of 0.000: participants digitised published curves or probed the
3 public soils. The host says private scores show no sign of a leak.

## Rules that matter here

- Competition data: non-commercial use, competition and academic research only. Never commit or publish it.
- External data and models: allowed if publicly available and free (or of reasonable cost) to all.
- Winner licence: non-exclusive, perpetual, any-purpose licence to the sponsor for the submission and its code;
  the code must include training and inference and a description of the environment.
- One Kaggle account per person.

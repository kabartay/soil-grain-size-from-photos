# Data facts

Measured on the download of 2026-11-24 (`kaggle competitions download soil-grain-size-from-photos`, 0.4 GB,
unzipped into `data/raw/`). Reproduce the tables with `.venv/bin/python -m soilgsd inventory`.

## Files

| File | Contents |
|---|---|
| `Training_labels_updated.csv` | 24 training soils, `sample_id` + 11 curve points |
| `sample_submission.csv` | the 10 test ids (all `HPC_*`), zero placeholders |
| `ppm_updated.csv` | 5 phones: native width, height, pixels per mm at 21 cm |
| `Training-All_Photos_updated/Training-All_Photos_updated/` | 127 training photos |
| `Test_All_Photos/Test_All_Photos/` | 35 test photos |

There is no `test.csv` despite the data page; the test ids come from `sample_submission.csv`.

## Photos and scale

| Split | Camera | Stored size (px) | Native ppm | Effective ppm | Photos |
|---|---|---|---|---|---|
| train | Motorola Edge | 1600 x 720 | 11.49 | 4.60 | 69 |
| train | Samsung A52 | 1599 x 1200 | 26.33 | 4.55 | 55 |
| train | Motorola Edge 60 Fusion | 4096 x 2304 | 12.47 | 12.46 | 3 (H374 only) |
| test | iPhone 14 | 4032 x 3024 | 13.94 | 13.94 | 14 |
| test | iPhone 16 | 5712 x 4284 | 19.53 | 19.52 | 21 |

- **The host downsampled the training photos** (Motorola Edge 4000 -> 1600 px, Samsung 9248 -> 1599 px, aspect ratios
  kept) but `ppm_updated.csv` gives native-resolution values. The real scale is `ppm x stored long side / native
  long side` (`Camera.effective_ppm`). Same soil, same scale after the correction: H405 and H181 look alike on both
  phones (contact sheet, 2026-11-24). Public notebooks report the fix alone moved public LB from 96 to 77.
- **Test photos are full resolution and from iPhones only**; no training photo is from an iPhone. At 4.5 px/mm a
  pixel is 0.22 mm, so grains below about 0.5 mm are not resolved on training photos; everything finer (silt,
  clay, fine sand) is inferred from indirect texture.
- Training photos carry no EXIF; test and H374 photos do, with orientation tags 1, 3 and 6. Loading applies the EXIF
  rotation and takes the first frame (some iPhone files are reported as MPO).
- File names: train `<Camera>_<id>_<nn>.jpg`; test `<Camera>_<id> (<n>).JPG`, once without the index
  (`iPhone16_HPC_Kleinkummerfeld 9-4.JPG`), once with an extra underscore (`iPhone_16_...`). Muenster is spelled
  `Münster_BS6_9,0-10m` in files (unzip can mangle the umlaut to `M++nster`) and `Muenster_BS6_9_0-10m` in the
  submission; `normalise_key` folds both.
- The photo edges show the tray's dark frame, and Samsung photos show the whole tray and the lamp; the default crop
  keeps the centre 60% of each side.
- Photos per soil: training 3 to 8; test 3 to 5. 21 training soils have both Motorola Edge and Samsung photos;
  H366 is Motorola Edge only, H637 Samsung only, H374 Motorola Edge 60 Fusion only.

## Labels

- Fines (finer than 0.063 mm): min 0.8%, median 16.5%, max 89.6%. Passing 2 mm: min 22.8%, median 57.8%, max 100%.
- Only H038 and H374 have material above 63 mm. Five soils have exactly 0 at 0.002 mm (H181, H183, H516, H615,
  H616).
- Nearest training neighbour by EMD: H366, H367, H371, H372 are within 3.5 to 5.3 of each other (one site, almost
  the same soil); H181/H183 7.4. Near-twins also cross site groups (H038-H637 8.1, H368-H615 6.0).
- Site groups (`site_groups`, same letter and id gap at most 12) give 13 groups:
  F827 | G190 | H030 H037 H038 | H126 | H181 H183 | H366 H367 H368 H371 H372 H374 | H405 | H493 | H516 | H549 |
  H615 H616 H617 | H637 | H666 H668.
- H374 is the dominant label outlier in public notebooks (one notebook: 98.9% of a repair method's gain came from it).

## Test soils

10 soils from 5 sites (Airbus x3, Kleinkummerfeld x4, Audorfring, Muenster, Testfeld Lidl WHV), none of them
from a training site. Public leaderboard = 3 fixed soils, private = 7. Visually: Kleinkummerfeld and Airbus look like
sands, Audorfring like sandy gravel, Testfeld Lidl WHV and Muenster coarse.

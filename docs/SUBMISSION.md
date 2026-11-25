# Submitting

CSV-upload competition: the file is made locally and uploaded with the Kaggle CLI. Every submission needs the
owner's approval first (5 a day, 2 final picks, deadline 2026-11-30 11:00 UTC).

## Steps

1. Commit; the run records the git sha (`+dirty` marks uncommitted package changes).
2. Cross-validate the configuration and save it: `.venv/bin/python -m soilgsd evaluate ... --name <run>`.
3. Write the file with the same options: `.venv/bin/python -m soilgsd predict ... --out submissions/<name>.csv`.
   It runs `check-submission` and prints the ten predicted curves; look at them (sands should not get gravel).
4. With approval: `kaggle competitions submit soil-grain-size-from-photos -f submissions/<name>.csv -m "<name> <sha>"`.
5. Record the public score in the submissions table of `docs/DESIGN.md`, with the CV scores next to it. The
   public score covers 3 soils and is not used to choose between configurations.

## Final picks

Selected on Kaggle by the owner on 2026-11-25 (plan agreed the same day): **v1** (`submissions/v1_ridge_knn.csv`) and **v2**
(`submissions/v2_v1_priors.csv`, made by `apply-priors` from v1 at `cc357c0`). The two differ mainly on the test
sands' fines (v1 33-45%, v2 5-11%), so whichever way the truth falls, one pick is on the right side.

## Reproducing the final picks

`scripts/reproduce.sh` rebuilds both files from the competition data with a fresh cache and checks them against the
SHA-256 of the submitted files (line endings normalised): verified on 2026-11-25, both OK, 5 min 48 s on the shared
Mac with 4 workers. This is the code delivery the prize conditions ask for: training (fit on the 24 soils) and
inference in one command, environment in `requirements.txt` (Python 3.12).

## General guidance

Two picks; the better private score counts. Pick by `site` and `camera` CV, preferring two different
approaches (for example the best texture model and the best blend with a second feature family) over two variants of
one model. Picks must be reproducible from the repo at a recorded sha (prize condition).

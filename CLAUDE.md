# Working rules for this repository

Personal Kaggle entry (not Finkele work). Repository, docs and chat are in English.

## Read first

`docs/COMPETITION.md` (rules, metric, deadline, host rulings), `docs/DATA.md` (measured data facts),
`docs/ARCHITECTURE.md` (layers, where code goes), `docs/DESIGN.md` (decisions and every result, failures included),
`docs/SUBMISSION.md` (how a submission is made and recorded).

## Competition essentials

- Final deadline **2026-11-30 11:00 UTC**. 5 submissions a day, 2 final picks; the better of the two private
  scores counts. Ranking is on the **private** leaderboard only (7 of the 10 test soils); the public one is 3
  fixed soils and is probed by others, so it is a sanity check, never a selection criterion.
- Ask the owner before every Kaggle submission unless told to submit freely.
- **Ineligible (host, discussion 747242):** values digitised from the published GRAI2/GRAI3 sieve curves, any
  other published lab result for the HPC test soils, and running the test photos through the GRAI3 model or demo.
  Never use, download or look these up. Prize eligibility requires handing over code that reproduces the submission.
- External training data is allowed if public and free to all; check its licence first and record it in
  `docs/DESIGN.md` (the CC BY-NC question for prize winners is unanswered by the host).
- Competition data is non-commercial use only: never commit it or upload it anywhere public.
- Public notebooks and downloaded code (`refs/notebooks/`) are read as text only, never executed.

## Code

- Clean architecture: domain <- application <- adapters <- interfaces; `tests/test_architecture.py` enforces it.
  New feature extractors and models are adapters implementing the ports in `soilgsd/application/ports.py`,
  registered by name in `soilgsd/interfaces/cli.py`.
- New code gets type hints and docstrings. Lint with `.venv/bin/ruff check soilgsd tests scripts`.
- Run tools with `.venv/bin/python` (Python 3.12). `.venv/bin/python -m pytest` before every commit.
- Every prediction leaves through `soilgsd.domain.grid.repair`; every submission file through `check-submission`.

## Validation and adoption

- Three schemes: `loso`, `site` (primary; site groups from `site_groups`), `camera` (site + other cameras only).
- Adoption rule: `compare` shows the site-group bootstrap 95% CI of the gain above zero on `site`, and `camera`
  does not get worse. With 13 site groups only large gains pass; record the outcome either way.
- Record every run, adopted or not, in the results table of `docs/DESIGN.md`; save it with `--name` to `runs/`.

## Machine

- The Mac is shared with a 24/7 pipeline and other sessions (load average 93 on 2026-11-24). Check `uptime` and
  `memory_pressure` first; keep `--workers` at 4 or below.
- Kaggle GPU and paid GPUs: not for this project unless the owner says so. Local MPS is fine for small
  pretrained-feature jobs (162 photos).

## Git

- Author `mukharbek.organokov@gmail.com`. No Claude or AI attribution trailers.
- Remote github.com/kabartay/soil-grain-size-from-photos is **PRIVATE** until the competition ends (owner,
  2026-11-24); the owner makes it public later. Before that, check nothing derived from the competition data
  is tracked.
- Code licence: MIT (the winner licence in the rules needs a permissive grant).

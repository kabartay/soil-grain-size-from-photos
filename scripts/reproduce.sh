#!/usr/bin/env bash
# Rebuild both final submissions from the competition files and check them against the submitted files' SHA-256.
#
#   scripts/reproduce.sh            # uses data/raw and a fresh cache in build/reproduce-cache
#
# Needs: Python 3.12 venv with requirements.txt (.venv), the unzipped competition data in data/raw (or SOILGSD_DATA).
# Takes about 5 minutes with 4 workers. Exits non-zero if a file differs from what was submitted.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=.venv/bin/python
OUT=build/reproduce
export SOILGSD_CACHE=build/reproduce-cache   # fresh cache: nothing reused from earlier runs
rm -rf "$OUT" "$SOILGSD_CACHE"
mkdir -p "$OUT"

# v1: texture features at 4.5 px/mm, ridge on logit-PCA(3) (alpha 30) + kNN per-point median (k 5), averaged.
"$PY" -m soilgsd predict --model ridge+knn --param alpha=30 --out "$OUT/v1_ridge_knn.csv"
# v2: v1 plus the fixed physical rules (soilgsd/domain/priors.py): clean sands and the coarse shift.
"$PY" -m soilgsd apply-priors "$OUT/v1_ridge_knn.csv" --out "$OUT/v2_v1_priors.csv"

# SHA-256 of the files submitted to Kaggle (v1 2026-11-24, v2 2026-11-25), after normalising line endings to LF.
status=0
check() {  # name expected-sha256 (bash 3.2 compatible: no associative arrays)
  local got
  got=$(tr -d '\r' < "$OUT/$1" | shasum -a 256 | cut -d' ' -f1)
  if [[ "$got" == "$2" ]]; then echo "OK        $1"; else echo "DIFFERENT $1 ($got)"; status=1; fi
}
check v1_ridge_knn.csv 9edacbde7c813be6264a0034352f1ec06d9e635b21f1b8ecd6d54617e6bfe5c8
check v2_v1_priors.csv 8d082cd9cc0b9b51f8d0f223367cae75453e1a0abcff84461d213d001b93ecef
exit $status

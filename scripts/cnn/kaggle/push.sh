#!/usr/bin/env bash
# Upload the package and the CNN script as a PRIVATE Kaggle dataset, then push one PRIVATE GPU script kernel per
# configuration. Usage: scripts/cnn/kaggle/push.sh [dataset|kernels|all]  (default all).
# Nothing from the competition data is uploaded: the kernels attach the competition as an input.
set -euo pipefail
cd "$(dirname "$0")/../../.."
USER_NAME=muhakabartay
DATASET=soilgsd-code
BUILD=data/kaggle_build
export KAGGLE_DISABLE_VERSION_CHECK=1
what=${1:-all}

build_dataset() {
  rm -rf "$BUILD/dataset" && mkdir -p "$BUILD/dataset"
  zip -qr "$BUILD/dataset/soilgsd.zip" soilgsd -x '*__pycache__*'
  cp scripts/cnn/train_cnn.py "$BUILD/dataset/"
  cat > "$BUILD/dataset/dataset-metadata.json" <<JSON
{"title": "$DATASET", "id": "$USER_NAME/$DATASET", "licenses": [{"name": "other"}]}
JSON
  if kaggle datasets status "$USER_NAME/$DATASET" >/dev/null 2>&1; then
    kaggle datasets version -p "$BUILD/dataset" -m "$(git rev-parse --short HEAD)"
  else
    kaggle datasets create -p "$BUILD/dataset"
  fi
}

push_kernel() {  # $1 slug suffix, $2 python list of arguments
  local dir="$BUILD/kernel-$1"
  rm -rf "$dir" && mkdir -p "$dir"
  sed "s|@ARGS@|$2|" scripts/cnn/kaggle/launcher.py.in > "$dir/run.py"
  cat > "$dir/kernel-metadata.json" <<JSON
{"id": "$USER_NAME/soil-cnn-$1", "title": "soil-cnn-$1", "code_file": "run.py", "language": "python",
 "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": true,
 "dataset_sources": ["$USER_NAME/$DATASET"], "competition_sources": ["soil-grain-size-from-photos"],
 "kernel_sources": []}
JSON
  kaggle kernels push -p "$dir"
}

if [[ $what == dataset || $what == all ]]; then build_dataset; fi
if [[ $what == kernels || $what == all ]]; then
  push_kernel mnv3-grey '["--arch", "mobilenet_v3_small", "--channels", "grey", "--seeds", "0", "1"]'
  push_kernel cnxt-grey '["--arch", "convnext_tiny", "--channels", "grey", "--seeds", "0"]'
fi

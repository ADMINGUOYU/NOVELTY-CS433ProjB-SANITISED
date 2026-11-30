#!/bin/bash
# file: run.sh
# Build the local reference database and package a run using the project .venv.

set -euo pipefail

# [SETUP] ====================================
PYTHON="python3"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
REQUIREMENTS="./models/v0_naive_predictor/requirements.txt"
CORPUS="./data/openalex_dataset/works.csv"
ENCODER_ASSETS="./data/openalex_tagger_v3/converted"
RESULTS_ROOT="./results"
TOP_K="20"
DECAY_PER_YEAR="0.1"
# local (current) settings
DEVICE="/GPU:0"
BATCH_SIZE="32"
CHUNK_SIZE="256"
# remote (copied) settings
REMOTE_BATCH_SIZE="8"
REMOTE_CHUNK_SIZE="256"
# Optional [local] TensorFlow wheels
DEPENDENCY_WHEELHOUSE=""
# Optional wheel source and target
# empty values use the current platform and Python
WHEELHOUSE=""
TARGET_PLATFORM=""
TARGET_PYTHON_VERSION=""
TARGET_IMPLEMENTATION=""
TARGET_ABI=""
# ============================================

cd "$ROOT"

export PYTHON PYTHONNOUSERSITE=1

# In case you need to remove existing TensorFlow packages
# if [ -x "$ROOT/.venv/bin/python" ] && "$ROOT/.venv/bin/python" -m pip show tensorflow-cpu >/dev/null 2>&1; then
#     "$ROOT/.venv/bin/python" -m pip uninstall -y tensorflow-cpu tensorflow
# fi

# Install dependencies
if [ -d "$DEPENDENCY_WHEELHOUSE" ]; then
    bash utility/environment_helper.sh install "$REQUIREMENTS" "$DEPENDENCY_WHEELHOUSE"
else
    bash utility/environment_helper.sh install "$REQUIREMENTS"
fi

# build arguments
OPTIONS=(--corpus "$CORPUS" --encoder-assets "$ENCODER_ASSETS" --results-root "$RESULTS_ROOT"
         --device "$DEVICE" --remote-batch-size "$REMOTE_BATCH_SIZE" --remote-chunk-size "$REMOTE_CHUNK_SIZE"
         --top-k "$TOP_K" --decay-per-year "$DECAY_PER_YEAR" --batch-size "$BATCH_SIZE" --chunk-size "$CHUNK_SIZE")
[ -z "$WHEELHOUSE" ] || OPTIONS+=(--wheelhouse "$WHEELHOUSE")
[ -z "$TARGET_PLATFORM" ] || OPTIONS+=(--target-platform "$TARGET_PLATFORM")
[ -z "$TARGET_PYTHON_VERSION" ] || OPTIONS+=(--target-python-version "$TARGET_PYTHON_VERSION")
[ -z "$TARGET_IMPLEMENTATION" ] || OPTIONS+=(--target-implementation "$TARGET_IMPLEMENTATION")
[ -z "$TARGET_ABI" ] || OPTIONS+=(--target-abi "$TARGET_ABI")
exec "$ROOT/.venv/bin/python" -m models.v0_naive_predictor.pipeline "${OPTIONS[@]}"

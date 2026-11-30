#!/bin/bash
# file: run.sh
# Build the local reference database and package a run using the project .venv.

set -euo pipefail

# [SETUP] ====================================
PYTHON="python3"
NUM_THREADS="8"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
REQUIREMENTS="./models/v0_naive_predictor/requirements.txt"
DEPENDENCY_WHEELHOUSE="./wheelhouse"
CORPUS="./data/openalex_dataset/works.csv"
ENCODER_ASSETS="./data/openalex_tagger_v3/converted"
RESULTS_ROOT="./results"
TOP_K="20"
DECAY_PER_YEAR="0.1"
BATCH_SIZE="8"
CHUNK_SIZE="256"
# Optional wheel source and target
# empty values use the current platform and Python
WHEELHOUSE=""
TARGET_PLATFORM=""
TARGET_PYTHON_VERSION=""
TARGET_IMPLEMENTATION=""
TARGET_ABI=""
# ============================================

cd "$ROOT"

export NUM_THREADS
export OPENBLAS_NUM_THREADS="$NUM_THREADS" OMP_NUM_THREADS="$NUM_THREADS" MKL_NUM_THREADS="$NUM_THREADS"
export PYTHON PYTHONNOUSERSITE=1

# Install dependencies from bundled wheels when available
if [ -d "$DEPENDENCY_WHEELHOUSE" ]; then
    bash utility/environment_helper.sh install "$REQUIREMENTS" "$DEPENDENCY_WHEELHOUSE"
else
    bash utility/environment_helper.sh install "$REQUIREMENTS"
fi

# build arguments
OPTIONS=(--corpus "$CORPUS" --encoder-assets "$ENCODER_ASSETS" --results-root "$RESULTS_ROOT"
         --top-k "$TOP_K" --decay-per-year "$DECAY_PER_YEAR" --batch-size "$BATCH_SIZE" --chunk-size "$CHUNK_SIZE")
[ -z "$WHEELHOUSE" ] || OPTIONS+=(--wheelhouse "$WHEELHOUSE")
[ -z "$TARGET_PLATFORM" ] || OPTIONS+=(--target-platform "$TARGET_PLATFORM")
[ -z "$TARGET_PYTHON_VERSION" ] || OPTIONS+=(--target-python-version "$TARGET_PYTHON_VERSION")
[ -z "$TARGET_IMPLEMENTATION" ] || OPTIONS+=(--target-implementation "$TARGET_IMPLEMENTATION")
[ -z "$TARGET_ABI" ] || OPTIONS+=(--target-abi "$TARGET_ABI")
exec "$ROOT/.venv/bin/python" -m models.v0_naive_predictor.pipeline "${OPTIONS[@]}"

#!/bin/bash
# file: run.sh
# Build the local reference database and package a run using the project .venv.

set -euo pipefail

# [SETUP] ====================================
# Select the base interpreter by command name or full path; an environment override takes precedence
PYTHON="${PYTHON:-python3}"
NUM_THREADS="${NUM_THREADS:-8}"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
TOP_K=20
DECAY_PER_YEAR=0.1
BATCH_SIZE=8
CHUNK_SIZE=256
# ============================================

# [Main] Set the working directory and numerical thread limits
cd "$ROOT"
export NUM_THREADS
export OPENBLAS_NUM_THREADS="$NUM_THREADS" OMP_NUM_THREADS="$NUM_THREADS" MKL_NUM_THREADS="$NUM_THREADS"
export PYTHON PYTHONNOUSERSITE=1
# Install dependencies from bundled wheels when available
if [ -d "$ROOT/wheelhouse" ]; then
    bash utility/environment_helper.sh install models/v0_naive_predictor/requirements.txt "$ROOT/wheelhouse"
else
    bash utility/environment_helper.sh install models/v0_naive_predictor/requirements.txt
fi
# Run explicitly inside the project environment created with the selected interpreter
exec "$ROOT/.venv/bin/python" -m models.v0_naive_predictor.pipeline --top-k "$TOP_K" --decay-per-year "$DECAY_PER_YEAR" \
    --batch-size "$BATCH_SIZE" --chunk-size "$CHUNK_SIZE" "$@"

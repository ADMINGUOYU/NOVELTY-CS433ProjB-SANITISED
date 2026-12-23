#!/bin/bash
# file: remote_run.sh
# Run from the project root or a copied run folder

set -euo pipefail

# [SETUP] ====================================
PYTHON="python3"
NUM_THREADS="1"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
REQUIREMENTS="./models/v0_naive_predictor/remote_requirements.txt"
DEPENDENCY_WHEELHOUSE="./wheelhouse"
CONFIG="./run_config.json"
# NOTE: place of private CSVs here (or config)
SUBMISSIONS="./data/data_reference/demo_remote.csv"
RESULTS_ROOT="./results"
MEMORY_GIB="2"
# ============================================

cd "$ROOT"

export PYTHON NUM_THREADS
export OPENBLAS_NUM_THREADS="$NUM_THREADS" OMP_NUM_THREADS="$NUM_THREADS" MKL_NUM_THREADS="$NUM_THREADS"
export PYTHONNOUSERSITE=1

if [ -f "$ROOT/bundle_manifest.json" ]; then
    # Verify immutable bundle contents before installing dependencies
    "$PYTHON" -m utility.packer --verify "$ROOT"
fi

if [ -d "$DEPENDENCY_WHEELHOUSE" ]; then
    bash utility/environment_helper.sh install "$REQUIREMENTS" "$DEPENDENCY_WHEELHOUSE"
else
    bash utility/environment_helper.sh install "$REQUIREMENTS"
fi

exec "$ROOT/.venv/bin/python" -m models.v0_naive_predictor.remote_pipeline \
    --config "$CONFIG" --submissions "$SUBMISSIONS" \
    --results-root "$RESULTS_ROOT" --memory-gib "$MEMORY_GIB"

#!/bin/bash
# file: remote_average_correlation.sh
# Launch yearly mean similarity evaluation at submission and reviewer levels

set -euo pipefail

# [SETUP] ===============================================================
# Environment and dependencies
PYTHON="python3"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
REQUIREMENTS="./models/v0_correlation_predictor/remote_requirements.txt"
DEPENDENCY_WHEELHOUSE="./wheelhouse"

# Inputs
CONFIG="./run_config.json"
SUBMISSIONS="./data/data_reference/demo_remote.csv"

# Output
RESULTS_ROOT="./results"

# Remote execution
NUM_THREADS="1"
MEMORY_GIB="2"

# Analysis and plotting
PLOT_ROWS="5000"
SEED="42"
# =======================================================================

cd "$ROOT"

export PYTHON PYTHONNOUSERSITE=1
export NUM_THREADS
export OPENBLAS_NUM_THREADS="$NUM_THREADS" OMP_NUM_THREADS="$NUM_THREADS" MKL_NUM_THREADS="$NUM_THREADS"

if [ -f "$ROOT/bundle_manifest.json" ]; then
    "$PYTHON" -m utility.packer --verify "$ROOT"
fi

if [ -d "$DEPENDENCY_WHEELHOUSE" ]; then
    bash utility/environment_helper.sh install "$REQUIREMENTS" "$DEPENDENCY_WHEELHOUSE"
else
    bash utility/environment_helper.sh install "$REQUIREMENTS"
fi

exec "$ROOT/.venv/bin/python" -m models.v0_correlation_predictor.experiments.remote_average_correlation \
    --config "$CONFIG" --submissions "$SUBMISSIONS" --results-root "$RESULTS_ROOT" \
    --memory-gib "$MEMORY_GIB" --plot-rows "$PLOT_ROWS" --seed "$SEED"

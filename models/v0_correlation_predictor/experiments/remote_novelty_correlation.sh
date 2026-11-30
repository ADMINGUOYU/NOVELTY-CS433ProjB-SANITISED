#!/bin/bash
# file: remote_novelty_correlation.sh
# Launch the submission embedding correlation experiment

set -euo pipefail

# [SETUP] ===============================================================
# Environment and dependencies
PYTHON="python3"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
REQUIREMENTS="./models/v0_correlation_predictor/remote_requirements.txt"
DEPENDENCY_WHEELHOUSE="./wheelhouse"

# Inputs
CONFIG="./run_config.json"
SUBMISSIONS="./data/submissions/subs.csv"
TEXTS="./data/submissions/sub_texts.csv"

# Output
RESULTS_ROOT="./results"

# Remote execution
NUM_THREADS="1"
BATCH_SIZE="8"
MEMORY_GIB="2"

# Analysis and plotting
COMPONENTS="20"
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

exec "$ROOT/.venv/bin/python" -m models.v0_correlation_predictor.experiments.remote_novelty_correlation \
    --config "$CONFIG" --submissions "$SUBMISSIONS" --texts "$TEXTS" --results-root "$RESULTS_ROOT" --components "$COMPONENTS" \
    --batch-size "$BATCH_SIZE" --memory-gib "$MEMORY_GIB" --plot-rows "$PLOT_ROWS" --seed "$SEED"

#!/bin/bash
# file: remote_run.sh
# Run the packaged v3 analysis against the private submission dataset

set -euo pipefail

# [SETUP] ====================================
PYTHON="python3"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
REQUIREMENTS="./models/v3_emb_predictor/remote_requirements.txt"
WHEELHOUSE="./wheelhouse"

# Private dataset inputs; configure these on the remote machine
SUBMISSIONS="./data/data_reference/demo_remote.csv"

# Retrieval and similarity analysis
MIN_PRIOR="50"
BATCH_SIZE="4"
CHUNK_SIZE="256"
TOP_KS='[1, 3, 5, 10, 15, 20, 30, 50, 100, 200, 1000]'
TOP_SHARES='[0.001, 0.01, 0.05]'
FIXED_POOL="3000"
FIXED_DRAWS="3"
K_TIME="10"

# Time and citation measures
DECAYS='{"none": null, "lin10": ["linear", 10], "lin20": ["linear", 20], "exp2": ["exp", 2], "exp5": ["exp", 5], "exp10": ["exp", 10], "exp20": ["exp", 20], "biexp2_20": ["biexp", [2, 20]], "win5": ["window", 5], "win10": ["window", 10]}'
WINDOW_YEARS='[3, 5, 10, 15]'
SPLIT_YEARS='[3, 5]'
FAME_SPEED_DECAY="exp5"
FAME_SPEED_FACTOR="3.0"
EVERGREEN='["exp5", "exp10"]'
FAME_TOP_SHARE="0.1"
FAME_SHARE_SWEEP='[0.01, 0.05, 0.25]'
FAME_MIN_AGE="3"

# Optional earlier-submission and text-only analyses
RUN_STEP_7="1"
RUN_STEP_8="1"
SUB_WINDOWS='[1, 2, 3]'
SUB_MIN_POOL="50"
DUPLICATE_SIMILARITY="0.95"
RIDGE_STRENGTHS='[0.01, 0.1, 1.0, 10.0, 100.0]'
FORWARD_MIN_YEARS="3"
BENCHMARK_MIN_ROWS="200"
JOINT_MIN_ROWS_PER_PARAMETER="10"
RESIDUAL_MEASURES='["top10_mean", "win5y_top10_mean", "recent5y_sim", "sub2y_top10_mean"]'

# Manuscript-grouped evaluation
FOLDS="5"
REPEATS="1"
SEED="433"

# Device, output and cache settings
DEVICE="cpu"
MEMORY_GIB="2.0"
RESULTS_ROOT="./results"
CONFIG="./run_config.json"
CACHE="./data/cache"
NUM_THREADS="1"
# ============================================

cd "$ROOT"
export PYTHON PYTHONNOUSERSITE=1 NUM_THREADS
export OPENBLAS_NUM_THREADS="$NUM_THREADS" OMP_NUM_THREADS="$NUM_THREADS" MKL_NUM_THREADS="$NUM_THREADS"

# Set cache homes before loading Torch or Hugging Face libraries.
CACHE="$(realpath -m -- "$CACHE")"
export HF_HOME="$CACHE"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export SENTENCE_TRANSFORMERS_HOME="$HF_HUB_CACHE"
export TRANSFORMERS_CACHE="$HF_HUB_CACHE"
export TORCH_HOME="$HF_HOME/torch"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# Verify packed sources, then install the CPU dependencies from the wheelhouse.
if [ -f "$ROOT/bundle_manifest.json" ]; then
    "$PYTHON" -m utility.packer --verify "$ROOT"
fi
if [ -d "$WHEELHOUSE" ]; then
    bash utility/environment_helper.sh install "$REQUIREMENTS" "$WHEELHOUSE"
else
    bash utility/environment_helper.sh install "$REQUIREMENTS"
fi

# Launch only the remote pipeline; experiments have their own entry points.
exec "$ROOT/.venv/bin/python" -m models.v3_emb_predictor.remote_pipeline \
    --submissions "$SUBMISSIONS" \
    --min-prior "$MIN_PRIOR" \
    --batch-size "$BATCH_SIZE" \
    --chunk-size "$CHUNK_SIZE" \
    --top-ks "$TOP_KS" \
    --top-shares "$TOP_SHARES" \
    --fixed-pool "$FIXED_POOL" \
    --fixed-draws "$FIXED_DRAWS" \
    --k-time "$K_TIME" \
    --decays "$DECAYS" \
    --window-years "$WINDOW_YEARS" \
    --split-years "$SPLIT_YEARS" \
    --fame-speed-decay "$FAME_SPEED_DECAY" \
    --fame-speed-factor "$FAME_SPEED_FACTOR" \
    --evergreen "$EVERGREEN" \
    --fame-top-share "$FAME_TOP_SHARE" \
    --fame-share-sweep "$FAME_SHARE_SWEEP" \
    --fame-min-age "$FAME_MIN_AGE" \
    --run-step-7 "$RUN_STEP_7" \
    --run-step-8 "$RUN_STEP_8" \
    --sub-windows "$SUB_WINDOWS" \
    --sub-min-pool "$SUB_MIN_POOL" \
    --duplicate-similarity "$DUPLICATE_SIMILARITY" \
    --ridge-strengths "$RIDGE_STRENGTHS" \
    --forward-min-years "$FORWARD_MIN_YEARS" \
    --benchmark-min-rows "$BENCHMARK_MIN_ROWS" \
    --joint-min-rows-per-parameter "$JOINT_MIN_ROWS_PER_PARAMETER" \
    --residual-measures "$RESIDUAL_MEASURES" \
    --folds "$FOLDS" \
    --repeats "$REPEATS" \
    --seed "$SEED" \
    --device "$DEVICE" \
    --memory-gib "$MEMORY_GIB" \
    --results-root "$RESULTS_ROOT" \
    --config "$CONFIG" \
    --cache "$CACHE"

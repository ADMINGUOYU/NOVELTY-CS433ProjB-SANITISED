#!/bin/bash
# file: remote_run.sh
# Run the packaged temporal experiment against private submission files

set -euo pipefail

# [SETUP] ====================================
PYTHON="python3"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
REQUIREMENTS="./models/v5_emb_predictor_with_time/remote_requirements.txt"
WHEELHOUSE="./wheelhouse"

# Combined submission metadata, text and individual reviewer responses.
# Set the input CSV path here.
SUBMISSIONS="./data/data_reference/demo_remote.csv"

# Retrieval settings
TOP_K="10"
MIN_PRIOR="50"
CHUNK_SIZE="256"

# k-fold cross-validation
FOLDS="5"
# validation repeats
REPEATS="3"
# random seed
SEED="433"
# NOTE: to reduce overhead, each single paper embedding used PCA dimension reduction
# NOTE: PCA fit on the training fold
COMPONENTS="32"
# Network hyperparameters
WIDTH="32"
HEADS="2"
LAYERS="1"
DROPOUT="0.2"
ABSOLUTE_SCALE="10.0"
FREQUENCIES="4"
MIN_PERIOD="1.0"
MAX_PERIOD="64.0"
LEARN_FREQUENCIES="1"
# Temporal hyperparameters
TIME_ORIGIN="2000-01-01"
DAYS_PER_YEAR="365.25"
# Training hyperparameters
EPOCHS="150"
LEARNING_RATE="0.001"
WEIGHT_DECAY="0.01"
# Device settings
DEVICE="cpu"
NUM_THREADS="1"
MEMORY_GIB="2.0"

# output root directory for the results
# YOU DON'T NEED TO CHANGE THIS
RESULTS_ROOT="./results"
# CONFIG path
# YOU DON'T NEED TO CHANGE THIS
CONFIG="./run_config.json"

# HF / transformers model cache directory
CACHE_PATH="./data/cache"
# ============================================

cd "$ROOT"

export PYTHON PYTHONNOUSERSITE=1 NUM_THREADS
export OPENBLAS_NUM_THREADS="$NUM_THREADS" OMP_NUM_THREADS="$NUM_THREADS" MKL_NUM_THREADS="$NUM_THREADS"

# Resolve either a repository-relative or an absolute cache directory
CACHE_PATH="$(realpath -m -- "$CACHE_PATH")"
export HF_HOME="$CACHE_PATH"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export SENTENCE_TRANSFORMERS_HOME="$HF_HUB_CACHE"
export TRANSFORMERS_CACHE="$HF_HUB_CACHE"
export TORCH_HOME="$HF_HOME/torch"

# verify the bundle integrity
# NOTE: if you wanna to turn this off, the quickest way is to
#       hack './utility/packer.py' -> def verify_manifest(root: Path) -> None function
#       to let it directly return
if [ -f "$ROOT/bundle_manifest.json" ]; then
    "$PYTHON" -m utility.packer --verify "$ROOT"
fi

# install dependencies (if wheelhouse is provided, install from it)
if [ -d "$WHEELHOUSE" ]; then
    bash utility/environment_helper.sh install "$REQUIREMENTS" "$WHEELHOUSE"
else
    bash utility/environment_helper.sh install "$REQUIREMENTS"
fi

# launch the remote pipeline
exec "$ROOT/.venv/bin/python" -m models.v5_emb_predictor_with_time.remote_pipeline \
    --config "$CONFIG" --submissions "$SUBMISSIONS" \
    --top-k "$TOP_K" --min-prior "$MIN_PRIOR" --chunk-size "$CHUNK_SIZE" \
    --results-root "$RESULTS_ROOT" --folds "$FOLDS" --repeats "$REPEATS" --seed "$SEED" \
    --components "$COMPONENTS" --width "$WIDTH" --heads "$HEADS" --layers "$LAYERS" --dropout "$DROPOUT" \
    --time-origin "$TIME_ORIGIN" --days-per-year "$DAYS_PER_YEAR" --absolute-scale "$ABSOLUTE_SCALE" \
    --frequencies "$FREQUENCIES" --min-period "$MIN_PERIOD" --max-period "$MAX_PERIOD" \
    --learn-frequencies "$LEARN_FREQUENCIES" --epochs "$EPOCHS" --learning-rate "$LEARNING_RATE" \
    --weight-decay "$WEIGHT_DECAY" --device "$DEVICE" --memory-gib "$MEMORY_GIB" --cache "$CACHE_PATH"

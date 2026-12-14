#!/bin/bash
# file: run_sbert.sh
# Build the SBERT dictionary and evaluate ridge and LSTM in the active Conda environment

set -euo pipefail

# [SETUP] ====================================
PYTHON="python"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd)"
SUBMISSIONS="./data/novelty_nlp/peerread/submissions.csv"
CORPUS="./data/novelty_nlp/openalex_dataset/works.csv"
CACHE_ROOT="./data/novelty_nlp/cache"
RESULTS_ROOT="./results"
MODEL_ID="sentence-transformers/all-mpnet-base-v2"
MODEL_REVISION="main"
MAX_LENGTH="384"
DEVICE="cuda"
BATCH_SIZE="8"
TOP_K="10"
DATE_POLICY="venue_year_start"
CHUNK_SIZE="256"

FOLDS="5"
REPEATS="3"
SEED="433"
COMPONENTS="32"
RIDGE_ALPHA="100.0"
RECURRENT="lstm"
HIDDEN="16"
DROPOUT="0.2"
EPOCHS="150"
LEARNING_RATE="0.001"
WEIGHT_DECAY="0.01"
# ============================================

cd "$ROOT"
# Set homes before Python starts; the module also applies these paths for direct invocation.
export HF_HOME="$CACHE_ROOT/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export SENTENCE_TRANSFORMERS_HOME="$HF_HUB_CACHE"
export HF_ASSETS_CACHE="$HF_HOME/assets"
export HF_XET_CACHE="$HF_HOME/xet"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TRANSFORMERS_CACHE="$HF_HUB_CACHE"
export TORCH_HOME="$CACHE_ROOT/torch"
export TORCHINDUCTOR_CACHE_DIR="$TORCH_HOME/inductor"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
exec "$PYTHON" -m models.novelty_nlp.models.v0_naive_emb_predictor.experiments.pipeline_sbert \
    --submissions "$SUBMISSIONS" --corpus "$CORPUS" --cache-root "$CACHE_ROOT" --results-root "$RESULTS_ROOT" \
    --model-id "$MODEL_ID" --model-revision "$MODEL_REVISION" \
    --max-length "$MAX_LENGTH" --device "$DEVICE" --batch-size "$BATCH_SIZE" \
    --folds "$FOLDS" --repeats "$REPEATS" --seed "$SEED" --components "$COMPONENTS" --ridge-alpha "$RIDGE_ALPHA" \
    --top-k "$TOP_K" --date-policy "$DATE_POLICY" --chunk-size "$CHUNK_SIZE" \
    --recurrent "$RECURRENT" --hidden "$HIDDEN" --dropout "$DROPOUT" --epochs "$EPOCHS" --learning-rate "$LEARNING_RATE" --weight-decay "$WEIGHT_DECAY"

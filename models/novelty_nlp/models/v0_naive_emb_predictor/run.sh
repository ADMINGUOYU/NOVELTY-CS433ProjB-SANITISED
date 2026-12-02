#!/bin/bash
# file: run.sh
# Build the dictionary and run matched ridge and GRU fold evaluations

set -euo pipefail

# [SETUP] ====================================
PYTHON="python"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
CORPUS="./data/novelty_nlp/openalex_dataset/works.csv"
SUBMISSIONS="./data/novelty_nlp/peerread/submissions.csv"
ENCODER_ASSETS="./data/novelty_nlp/openalex_tagger_v3"
RESULTS_ROOT="./results"

TOP_K="10"
DATE_POLICY="venue_year_start"
DOC_TYPE="Journal"
BATCH_SIZE="16"
CHUNK_SIZE="256"

FOLDS="5"
REPEATS="3"
SEED="433"
COMPONENTS="32"
RIDGE_ALPHA="100.0"
HIDDEN="16"
DROPOUT="0.2"
EPOCHS="150"
LEARNING_RATE="0.001"
WEIGHT_DECAY="0.01"
DEVICE="cuda"
# ============================================

# Use the activated CS433-novelty-nlp environment; run both approaches unconditionally.
cd "$ROOT"
exec "$PYTHON" -m models.novelty_nlp.models.v0_naive_emb_predictor.pipeline \
    --corpus "$CORPUS" --submissions "$SUBMISSIONS" --encoder-assets "$ENCODER_ASSETS" --results-root "$RESULTS_ROOT" \
    --top-k "$TOP_K" --date-policy "$DATE_POLICY" --doc-type "$DOC_TYPE" --batch-size "$BATCH_SIZE" --chunk-size "$CHUNK_SIZE" \
    --folds "$FOLDS" --repeats "$REPEATS" --seed "$SEED" --components "$COMPONENTS" --ridge-alpha "$RIDGE_ALPHA" \
    --hidden "$HIDDEN" --dropout "$DROPOUT" --epochs "$EPOCHS" --learning-rate "$LEARNING_RATE" \
    --weight-decay "$WEIGHT_DECAY" --device "$DEVICE"

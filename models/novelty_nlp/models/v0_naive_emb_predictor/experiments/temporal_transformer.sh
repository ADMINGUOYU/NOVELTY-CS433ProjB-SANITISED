#!/bin/bash
# file: temporal_transformer.sh
# Run all temporal feature configurations and matched controls

set -euo pipefail

# [SETUP] ====================================
PYTHON="python"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd)"
# Use a completed OpenAlex run at ./results/novelty_nlp/v0_naive_emb_predictor/<your run>
# or a SPECTER2/SBERT run; all provide embeddings, retrieved neighbours, dates and folds
# SBERT: ./results/novelty_nlp/v0_naive_emb_predictor/experiments/sbert/<your run>
SOURCE_RUN="./results/novelty_nlp/v0_naive_emb_predictor/<your run>"
SUBMISSIONS="./data/novelty_nlp/peerread/submissions.csv"
RESULTS_ROOT="./results"

COMPONENTS="32"
WIDTH="32"
HEADS="2"
LAYERS="1"
DROPOUT="0.2"

TIME_ORIGIN="2000-01-01"
DAYS_PER_YEAR="365.25"
ABSOLUTE_SCALE="10.0"
FREQUENCIES="4"
MIN_PERIOD="1.0"
MAX_PERIOD="64.0"
LEARN_FREQUENCIES="1"

SEED="433"
EPOCHS="150"
LEARNING_RATE="0.001"
WEIGHT_DECAY="0.01"
DEVICE="cuda"
# ============================================

cd "$ROOT"
exec "$PYTHON" -m models.novelty_nlp.models.v0_naive_emb_predictor.experiments.temporal_transformer \
    --source-run "$SOURCE_RUN" --submissions "$SUBMISSIONS" --results-root "$RESULTS_ROOT" \
    --components "$COMPONENTS" --width "$WIDTH" --heads "$HEADS" --layers "$LAYERS" --dropout "$DROPOUT" \
    --time-origin "$TIME_ORIGIN" --days-per-year "$DAYS_PER_YEAR" --absolute-scale "$ABSOLUTE_SCALE" \
    --frequencies "$FREQUENCIES" --min-period "$MIN_PERIOD" --max-period "$MAX_PERIOD" --learn-frequencies "$LEARN_FREQUENCIES" \
    --seed "$SEED" --epochs "$EPOCHS" --learning-rate "$LEARNING_RATE" --weight-decay "$WEIGHT_DECAY" --device "$DEVICE"

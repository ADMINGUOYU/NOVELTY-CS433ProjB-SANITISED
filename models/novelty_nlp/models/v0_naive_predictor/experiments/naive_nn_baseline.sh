#!/bin/bash
# file: naive_nn_baseline.sh
# Evaluate frozen-query ridge and MLP baselines in the active Conda environment

set -euo pipefail

# [SETUP] ====================================
PYTHON="python"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd)"
SOURCE_RUN="./results/novelty_nlp/v0_naive_predictor/<your run>"
SUBMISSIONS="./data/novelty_nlp/peerread/submissions.csv"
RESULTS_ROOT="./results"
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

cd "$ROOT"
exec "$PYTHON" -m models.novelty_nlp.models.v0_naive_predictor.experiments.naive_nn_baseline \
    --source-run "$SOURCE_RUN" --submissions "$SUBMISSIONS" --results-root "$RESULTS_ROOT" \
    --folds "$FOLDS" --repeats "$REPEATS" --seed "$SEED" --components "$COMPONENTS" \
    --ridge-alpha "$RIDGE_ALPHA" --hidden "$HIDDEN" --dropout "$DROPOUT" --epochs "$EPOCHS" \
    --learning-rate "$LEARNING_RATE" --weight-decay "$WEIGHT_DECAY" --device "$DEVICE"

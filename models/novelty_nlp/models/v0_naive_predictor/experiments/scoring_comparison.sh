#!/bin/bash
# file: scoring_comparison.sh
# Re-score cached neighbours without rebuilding the dictionary

set -euo pipefail

# [SETUP] ====================================
PYTHON="python"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd)"
SOURCE_RUN="./results/novelty_nlp/v0_naive_predictor/run_20261201T222555Z_f72889fc"
SUBMISSIONS="./data/novelty_nlp/peerread/submissions.csv"
RESULTS_ROOT="./results"
DECAY_PER_YEAR="0.1"
FOLDS="5"
REPEATS="3"
SEED="433"
# ============================================

cd "$ROOT"
exec "$PYTHON" -m models.novelty_nlp.models.v0_naive_predictor.experiments.scoring_comparison \
    --source-run "$SOURCE_RUN" --submissions "$SUBMISSIONS" --results-root "$RESULTS_ROOT" \
    --decay-per-year "$DECAY_PER_YEAR" --folds "$FOLDS" --repeats "$REPEATS" --seed "$SEED"

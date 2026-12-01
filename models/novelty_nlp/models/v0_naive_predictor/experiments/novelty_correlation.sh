#!/bin/bash
# file: novelty_correlation.sh
# Run the standalone PeerRead embedding and ORIGINALITY correlation experiment

set -euo pipefail

# [SETUP] ====================================
PYTHON="python"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd)"
SUBMISSIONS="./data/novelty_nlp/peerread/submissions.csv"
ENCODER_ASSETS="./data/novelty_nlp/openalex_tagger_v3"
RESULTS_ROOT="./results"
DOC_TYPE="Journal"
DEVICE="cuda"
BATCH_SIZE="8"
COMPONENTS="20"
PLOT_ROWS="5000"
SEED="42"
# ============================================

cd "$ROOT"
exec "$PYTHON" -m models.novelty_nlp.models.v0_naive_predictor.experiments.novelty_correlation \
    --submissions "$SUBMISSIONS" --encoder-assets "$ENCODER_ASSETS" --results-root "$RESULTS_ROOT" \
    --doc-type "$DOC_TYPE" --device "$DEVICE" --batch-size "$BATCH_SIZE" \
    --components "$COMPONENTS" --plot-rows "$PLOT_ROWS" --seed "$SEED"

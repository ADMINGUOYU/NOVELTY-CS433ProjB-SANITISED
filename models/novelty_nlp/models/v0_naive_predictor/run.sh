#!/bin/bash
# file: run.sh
# Build the reference dictionary and score PeerRead in the active Conda environment

set -euo pipefail

# [SETUP] ====================================
PYTHON="python"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
CORPUS="./data/novelty_nlp/openalex_dataset/works.csv"
SUBMISSIONS="./data/novelty_nlp/peerread/submissions.csv"
ENCODER_ASSETS="./data/novelty_nlp/openalex_tagger_v3"
RESULTS_ROOT="./results"
TOP_K="20"
DECAY_PER_YEAR="0.1"
SCORING_METHOD="time_decay_sum"
DATE_POLICY="venue_year_start"
DOC_TYPE="Journal"
DEVICE="cuda"
BATCH_SIZE="16"
CHUNK_SIZE="256"
# ============================================

cd "$ROOT"
exec "$PYTHON" -m models.novelty_nlp.models.v0_naive_predictor.pipeline \
    --corpus "$CORPUS" --submissions "$SUBMISSIONS" --encoder-assets "$ENCODER_ASSETS" \
    --results-root "$RESULTS_ROOT" --top-k "$TOP_K" --decay-per-year "$DECAY_PER_YEAR" \
    --scoring-method "$SCORING_METHOD" --date-policy "$DATE_POLICY" --doc-type "$DOC_TYPE" --device "$DEVICE" \
    --batch-size "$BATCH_SIZE" --chunk-size "$CHUNK_SIZE"

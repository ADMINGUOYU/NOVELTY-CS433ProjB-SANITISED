#!/bin/bash
# file: retrieval_audit.sh
# Inspect a completed dictionary and evaluate retrieved versus random prior context

set -euo pipefail

# [SETUP] ====================================
PYTHON="python"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.." && pwd)"
SOURCE_RUN="./results/novelty_nlp/v0_naive_emb_predictor/experiments/specter2/<your run>"
SUBMISSIONS="./data/novelty_nlp/peerread/submissions.csv"
PEERREAD_RAW="./data/novelty_nlp/peerread/raw"
REFERENCE_CACHE="./data/novelty_nlp/cache/peerread_references"
RESULTS_ROOT="./results"

SEED="433"
COMPONENTS="32"
RIDGE_ALPHA="100.0"
RANDOM_DRAWS="10"
AUDIT_PER_EXTREME="5"
DOWNLOAD_WORKERS="6"
# ============================================

cd "$ROOT"
exec "$PYTHON" -m models.novelty_nlp.models.v0_naive_emb_predictor.experiments.retrieval_audit \
    --source-run "$SOURCE_RUN" --submissions "$SUBMISSIONS" --peerread-raw "$PEERREAD_RAW" \
    --reference-cache "$REFERENCE_CACHE" --results-root "$RESULTS_ROOT" \
    --seed "$SEED" --components "$COMPONENTS" --ridge-alpha "$RIDGE_ALPHA" \
    --random-draws "$RANDOM_DRAWS" --audit-per-extreme "$AUDIT_PER_EXTREME" --download-workers "$DOWNLOAD_WORKERS"

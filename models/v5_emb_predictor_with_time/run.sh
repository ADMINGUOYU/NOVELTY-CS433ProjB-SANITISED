#!/bin/bash
# file: run.sh
# Build the public dictionary and package the private temporal experiment

set -euo pipefail

# [SETUP] ====================================
PYTHON="python3"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
REQUIREMENTS="./models/v5_emb_predictor_with_time/requirements.txt"

# the source of the intake knowledge-base dataset
# NOTE: configure this if you wanna switch to the cleaned version
CORPUS="./data/openalex_dataset/works.csv"

# encoder selection
ENCODER="sentence_transformers"
# NOTE: below is predefine setup, which one to use depends on 'ENCODER' above
OPENALEX_ASSETS="./data/openalex_tagger_v3/converted_torch"
SENTENCE_MODEL="sentence-transformers/all-mpnet-base-v2"

# output root directory for the results
# YOU DON'T NEED TO CHANGE THIS
RESULTS_ROOT="./results"

# [FOR REMOTE] dictionary (knowledge-base) retrieval top-k TODO: do not inherit on remote
TOP_K="10"

# [FOR REMOTE] minimum prior context for each submission to be eligible for retrieval TODO: do not inherit on remote
MIN_PRIOR="50"

# [FOR LOCAL] dataset batch size
BATCH_SIZE="32"

# [FOR LOCAL and REMOTE] chunk size for database writes TODO: do not inherit on remote
CHUNK_SIZE="256"

# [FOR LOCAL] device to run the encoder on (cpu or cuda)
DEVICE="cuda"

# [FOR LOCAL] HF / transformers model cache directory
CACHE_PATH="./data/cache"

# [FOR REMOTE] configure remote environment / OS
# script will fetch the dependencies files for the remote to install
WHEELHOUSE=""
TARGET_PLATFORM=""
TARGET_PYTHON_VERSION=""
TARGET_IMPLEMENTATION=""
TARGET_ABI=""
# ============================================

cd "$ROOT"

export PYTHON PYTHONNOUSERSITE=1
export HF_HOME="$ROOT/$CACHE_PATH"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export TORCH_HOME="$HF_HOME/torch"

bash utility/environment_helper.sh install "$REQUIREMENTS"

OPTIONS=(--corpus "$CORPUS" --encoder "$ENCODER" --openalex-assets "$OPENALEX_ASSETS"
         --sentence-model "$SENTENCE_MODEL" --results-root "$RESULTS_ROOT" --top-k "$TOP_K"
         --min-prior "$MIN_PRIOR" --batch-size "$BATCH_SIZE" --chunk-size "$CHUNK_SIZE" --device "$DEVICE")
[ -z "$WHEELHOUSE" ] || OPTIONS+=(--wheelhouse "$WHEELHOUSE")

[ -z "$TARGET_PLATFORM" ] || OPTIONS+=(--target-platform "$TARGET_PLATFORM")
[ -z "$TARGET_PYTHON_VERSION" ] || OPTIONS+=(--target-python-version "$TARGET_PYTHON_VERSION")
[ -z "$TARGET_IMPLEMENTATION" ] || OPTIONS+=(--target-implementation "$TARGET_IMPLEMENTATION")
[ -z "$TARGET_ABI" ] || OPTIONS+=(--target-abi "$TARGET_ABI")
[ -z "$CACHE_PATH" ] || OPTIONS+=(--cache "$CACHE_PATH")

exec "$ROOT/.venv/bin/python" -m models.v5_emb_predictor_with_time.pipeline "${OPTIONS[@]}"

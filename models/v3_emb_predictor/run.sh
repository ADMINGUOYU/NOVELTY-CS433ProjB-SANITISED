#!/bin/bash
# file: run.sh
# Build the public dictionary and package the private similarity analysis

set -euo pipefail

# [SETUP] ====================================
PYTHON="python3"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
REQUIREMENTS="./models/v3_emb_predictor/requirements.txt"

# the source of the intake knowledge-base dataset
# NOTE: configure this if you wanna switch to the cleaned version
CORPUS="./data/openalex_dataset/works.csv"

# encoder selection
ENCODER="sentence_transformers"
# NOTE: below is predefine setup, which one to use depends on 'ENCODER' above
OPENALEX_ASSETS="./data/openalex_tagger_v3/converted_torch"
SENTENCE_MODEL="sentence-transformers/all-mpnet-base-v2"

# Optional public citation snapshots (openalex_id and integer year columns)
CITATIONS_FIELD=""
CITATIONS_ALL=""

# output root directory for the results
# YOU DON'T NEED TO CHANGE THIS
RESULTS_ROOT="./results"

# [FOR LOCAL] dataset batch size
BATCH_SIZE="32"

# [FOR LOCAL] chunk size for database writes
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

# Resolve either a repository-relative or an absolute cache directory
CACHE_PATH="$(realpath -m -- "$CACHE_PATH")"
export HF_HOME="$CACHE_PATH"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export SENTENCE_TRANSFORMERS_HOME="$HF_HUB_CACHE"
export TRANSFORMERS_CACHE="$HF_HUB_CACHE"
export TORCH_HOME="$HF_HOME/torch"

bash utility/environment_helper.sh install "$REQUIREMENTS"

OPTIONS=(--corpus "$CORPUS" --encoder "$ENCODER" --openalex-assets "$OPENALEX_ASSETS"
         --sentence-model "$SENTENCE_MODEL" --results-root "$RESULTS_ROOT"
         --citations-field "$CITATIONS_FIELD" --citations-all "$CITATIONS_ALL"
         --cache "$CACHE_PATH" --batch-size "$BATCH_SIZE" --chunk-size "$CHUNK_SIZE" --device "$DEVICE")
[ -z "$WHEELHOUSE" ] || OPTIONS+=(--wheelhouse "$WHEELHOUSE")

[ -z "$TARGET_PLATFORM" ] || OPTIONS+=(--target-platform "$TARGET_PLATFORM")
[ -z "$TARGET_PYTHON_VERSION" ] || OPTIONS+=(--target-python-version "$TARGET_PYTHON_VERSION")
[ -z "$TARGET_IMPLEMENTATION" ] || OPTIONS+=(--target-implementation "$TARGET_IMPLEMENTATION")
[ -z "$TARGET_ABI" ] || OPTIONS+=(--target-abi "$TARGET_ABI")

exec "$ROOT/.venv/bin/python" -m models.v3_emb_predictor.pipeline "${OPTIONS[@]}"

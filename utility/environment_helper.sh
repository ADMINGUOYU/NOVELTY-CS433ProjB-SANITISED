#!/bin/sh
# file: environment_helper.sh
# Create, check or explicitly remove the root .venv; remote installation uses offline wheels.
# Usage: bash utility/environment_helper.sh install|check|remove REQUIREMENTS [WHEELHOUSE]

# set -eu: exit on error, unset variables
set -eu

# [SETUP] ====================================
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
VENV="$ROOT/.venv"
PYTHON="${PYTHON:-python3}"
# ============================================

ACTION="${1:-check}"
REQUIREMENTS="${2:-$ROOT/requirements.txt}"
WHEELHOUSE="${3:-}"

# if remove, delete the .venv and exit
if [ "$ACTION" = remove ]; then
    # This path is fixed to this project; the caller must explicitly request removal.
    rm -rf -- "$VENV"
    exit 0
fi

# check that the action is valid
# NOTE: for install and check 
if [ "$ACTION" != install ] && [ "$ACTION" != check ]; then
    echo "Expected install, check or remove." >&2
    exit 2
fi

# NOTE: Reject a stale environment instead of silently ignoring a different Python selection
# integrity code: check current Python identity
IDENTITY_CODE='import sys; print(sys.implementation.name, sys.version_info.major, sys.version_info.minor)'
SELECTED_IDENTITY=$("$PYTHON" -c "$IDENTITY_CODE")
if [ -x "$VENV/bin/python" ]; then
    VENV_IDENTITY=$("$VENV/bin/python" -c "$IDENTITY_CODE")
    if [ "$SELECTED_IDENTITY" != "$VENV_IDENTITY" ]; then
        echo "Selected Python ($SELECTED_IDENTITY) differs from .venv ($VENV_IDENTITY)." >&2
        echo "To switch, run: bash \"$ROOT/utility/environment_helper.sh\" remove; then rerun with PYTHON set." >&2
        exit 1
    fi
fi
# Create the .venv if it does not exist
if [ ! -x "$VENV/bin/python" ]; then
    if [ "$ACTION" = check ]; then
        echo "Missing .venv; run the helper with install." >&2
        exit 1
    fi
    # Create the virtual environment
    "$PYTHON" -m venv "$VENV"
fi
# Install the required dependencies
if [ "$ACTION" = install ]; then
    # if WHEELHOUSE is set, install from the local wheelhouse; otherwise, install from PyPI
    if [ -n "$WHEELHOUSE" ]; then
        "$VENV/bin/python" -m pip install --no-index --find-links "$WHEELHOUSE" -r "$REQUIREMENTS"
    else
        "$VENV/bin/python" -m pip install -r "$REQUIREMENTS"
    fi
fi
# Check that the installed packages are compatible
"$VENV/bin/python" -m pip check
# Check that the pinned requirements are installed
if [ -n "$WHEELHOUSE" ]; then
    "$VENV/bin/python" -m pip install --dry-run --no-index --find-links "$WHEELHOUSE" -r "$REQUIREMENTS"
fi

# if the requirements.txt is not the root one, print a hint
if [ "$REQUIREMENTS" != "$ROOT/requirements.txt" ]; then
    echo "HINT: check if you need to install the requirement file under project root ;-)" >&2
fi

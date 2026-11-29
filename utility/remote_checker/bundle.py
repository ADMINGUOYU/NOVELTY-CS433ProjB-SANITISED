# file: bundle.py
# bundle execution for model-specific checks

# import for type hinting
from __future__ import annotations

# import libraries
from contextlib import contextmanager
from collections.abc import Iterator
import os
from pathlib import Path
import shutil
import tempfile
from utility.packer import verify_manifest


# [Function] Prepare a disposable bundle for remote execution checks
@contextmanager
def relocated_bundle(bundle: Path, interpreter: str) -> Iterator[tuple[Path, Path, dict[str, str]]]:
    """
    Yield a copied bundle, unrelated working directory and offline environment.
    """
    # Check packed files before copying them into the temporary workspace
    verify_manifest(bundle.resolve())
    # Keep the copied environment disposable, with a path containing spaces.
    with tempfile.TemporaryDirectory(prefix = 'novelty_portability_') as temporary:
        working = Path(temporary)
        relocated = working / 'copied run with spaces'
        shutil.copytree(bundle, relocated, ignore = shutil.ignore_patterns('.venv', '__pycache__'))
        environment = dict(os.environ, PYTHON = interpreter, PIP_NO_INDEX = '1',
                           PIP_DISABLE_PIP_VERSION_CHECK = '1', PYTHONPATH = '',
                           OPENBLAS_NUM_THREADS = '1', OMP_NUM_THREADS = '1')
        yield relocated, working, environment

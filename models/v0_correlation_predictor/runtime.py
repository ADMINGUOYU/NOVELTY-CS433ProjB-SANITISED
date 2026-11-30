# file: runtime.py
# Run folders, atomic configuration records and memory reporting

# import for type hinting
from __future__ import annotations

# import libraries
import json
import platform
import resource
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
from utility.logging import log


# [Function] Create a fresh result folder
def create_run(root: Path, stage: str) -> Path:
    # Each invocation gets a fresh folder; no existing experiment is removed or overwritten.
    name = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8]
    folder = root / 'v0_correlation_predictor' / stage / ('run_' + name)
    folder.mkdir(parents = True, exist_ok = False)
    log(f'Run folder: {folder}')
    return folder


# [Function] Save a JSON record atomically
def write_json(path: Path, payload: dict) -> None:
    # Atomic replacement keeps a complete configuration visible if a process is interrupted.
    path.parent.mkdir(parents = True, exist_ok = True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, indent = 2, allow_nan = False) + '\n', encoding = 'utf-8')
    temporary.replace(path)


# [Function] Report peak resident memory
def memory_report() -> dict:
    # Convert the platform peak-memory measurement to MiB
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {'peak_rss_mib': rss / (1024 ** 2 if sys.platform == 'darwin' else 1024),
            'python': platform.python_version(), 'platform': platform.platform()}


# [Function] Apply the process memory cap
def limit_memory(gib: float = 2.0) -> None:
    # POSIX address-space limiting is stricter than RSS and is reported as such.
    if gib <= 0:
        raise ValueError('Memory budget must be positive.')
    budget = int(gib * 1024 ** 3)
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    if hard != resource.RLIM_INFINITY:
        budget = min(budget, hard)
    resource.setrlimit(resource.RLIMIT_AS, (budget, hard))

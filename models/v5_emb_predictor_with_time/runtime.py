# file: runtime.py
# Run-folder and JSON helpers shared by the local and remote pipelines

# for type hinting
from __future__ import annotations

# import libraries
from datetime import datetime, timezone
import json
import platform
from pathlib import Path
import resource
import sys
from uuid import uuid4
from utility.logging import log


# [Function] Create one timestamped result folder
def create_run(root: str | Path, stage: str) -> Path:
    folder = Path(root).resolve() / 'v5_emb_predictor_with_time' / stage
    folder.mkdir(parents = True, exist_ok = True)
    name = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8]
    output = folder / ('run_' + name)
    output.mkdir()
    (output / 'INCOMPLETE').write_text('Run in progress; see COMPLETE.json after success.\n')
    log(f'Run folder: {output}')
    return output


# [Function] Write JSON with paths and NumPy values represented as strings
def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, indent = 2, allow_nan = False, default = str) + '\n', encoding = 'utf-8')
    temporary.replace(path)


# [Function] Apply the supervisor-side process memory budget
def limit_memory(gib: float = 2.0) -> None:
    if gib <= 0:
        raise ValueError('Memory budget must be positive.')
    budget = int(gib * 1024 ** 3)
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    if hard != resource.RLIM_INFINITY:
        budget = min(budget, hard)
    resource.setrlimit(resource.RLIMIT_AS, (budget, hard))


# [Function] Report peak resident memory for the result record
def memory_report() -> dict:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024 ** 2 if sys.platform == 'darwin' else 1024
    return {'peak_rss_mib': rss / divisor, 'python': platform.python_version(),
            'platform': platform.platform()}

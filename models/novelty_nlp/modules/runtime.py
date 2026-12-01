# file: runtime.py
# Shared local result folders and configuration records for NLP model variants

from __future__ import annotations

# import libraries
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4
from utility.logging import log


# [Function] Give each pipeline or experiment invocation its own result folder
def create_run(root: str | Path, variant: str, experiment: str | None = None) -> Path:
    for name in (variant, experiment):
        if name is not None and (not name or Path(name).name != name or name in ('.', '..')):
            raise ValueError('Variant and experiment names must be single directory names.')
    folder = Path(root).resolve() / 'novelty_nlp' / variant
    if experiment:
        folder = folder / 'experiments' / experiment
    name = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8]
    folder = folder / ('run_' + name)
    folder.mkdir(parents = True, exist_ok = False)
    (folder / 'INCOMPLETE').write_text('Run in progress; see COMPLETE.json after successful completion.\n')
    log(f'Run folder: {folder}')
    return folder


# [Function] Write strict JSON atomically, preserving paths as strings
def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, indent = 2, allow_nan = False, default = str) + '\n', encoding = 'utf-8')
    temporary.replace(path)

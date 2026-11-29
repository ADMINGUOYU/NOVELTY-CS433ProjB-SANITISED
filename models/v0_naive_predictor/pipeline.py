# file: pipeline.py
# Build a public embedding database and a portable project-root bundle.
# run with `python -m models.v0_naive_predictor.pipeline`

# import for type hinting
from __future__ import annotations

# import libraries
import argparse
import os

# Keep direct module invocation as memory-bounded as the shell launchers, before NumPy imports.
for thread_variable in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[thread_variable] = '1'
import json
import platform
from pathlib import Path
import subprocess
import sys
import time
from dataset.openalex_dataset.dataset import OpenAlexDataset
from models.v0_naive_predictor.modules.encoder import Encoder
from models.v0_naive_predictor.runtime import create_run, memory_report, write_json
from utility.database import Database
from utility.logging import log
from utility.packer import copy_paths, file_digest, write_manifest


# [Function] Run the pipeline
def run(arguments: argparse.Namespace) -> Path:
    # Root resolution is identical in the repository and in a copied run-results folder.
    root = Path(__file__).resolve().parents[2]
    if not 1 <= arguments.batch_size <= 256 or not 1 <= arguments.chunk_size <= 4096:
        raise ValueError('Choose a batch of 1-256 and a retrieval chunk of 1-4096.')
    if not 1 <= arguments.top_k <= 10000 or not 0 <= arguments.decay_per_year <= 100:
        raise ValueError('Invalid top-k or annual decay.')
    encoder_kind = 'openalex_numpy'
    corpus = arguments.corpus
    if corpus is None or not corpus.is_file():
        raise FileNotFoundError('Provide an existing public corpus with --corpus.')
    source_assets = arguments.encoder_assets or root / 'data/openalex_tagger_v3/converted'
    if not (source_assets / 'verification.json').is_file():
        raise FileNotFoundError('Verified converted tagger assets are required. See pretrained_models/openalex_tagger_v3/README.md.')
    run_path = create_run(arguments.results_root, 'local')
    (run_path / 'INCOMPLETE').write_text('The bundle is not ready until COMPLETE.json is present.\n')
    started = time.monotonic()
    # The caller, not the generic packer, decides the repository-relative layout to preserve.
    required = root / 'models/v0_naive_predictor/remote_required_files.txt'
    selected = [line.strip() for line in required.read_text().splitlines() if line.strip() and not line.startswith('#')]
    pairs = []
    for relative in selected:
        path = (root / relative).resolve()
        if root not in path.parents:
            raise ValueError('Package source paths must be inside the project root.')
        pairs.append((path, run_path / relative))
    copy_paths(pairs)
    corpus_destination = run_path / 'data/openalex_dataset/works.csv'
    copy_paths([(corpus, corpus_destination)])
    if corpus.with_suffix('.meta.json').is_file():
        copy_paths([(corpus.with_suffix('.meta.json'), corpus_destination.with_suffix('.meta.json'))])
    asset_relative = 'data/openalex_tagger_v3/converted'
    assets = run_path / asset_relative
    copy_paths([(source_assets, assets)])
    encoder = Encoder(assets)
    configuration = {'schema_version': 1, 'encoder': encoder_kind, 'encoder_assets': asset_relative,
                     'database': 'data/reference_database/embeddings.sqlite', 'top_k': arguments.top_k,
                     'decay_per_year': arguments.decay_per_year, 'batch_size': arguments.batch_size,
                     'chunk_size': arguments.chunk_size, 'corpus': 'data/openalex_dataset/works.csv'}
    # Encode and index public records in bounded batches
    count = 0
    with Database(run_path / configuration['database'], chunk_size = arguments.chunk_size) as database:
        database.set_metadata('encoder_fingerprint', encoder.fingerprint)
        database.set_metadata('public_only', True)
        for batch in OpenAlexDataset(corpus_destination).batches(arguments.batch_size):
            vectors = encoder.encode(batch)
            for record, vector in zip(batch, vectors):
                database.add_entry(record['id'], vector, record['publication_date'],
                                   attributes = {'title': record['title'], 'journal': record['journal']})
                count += 1
            database.flush()
            if count % (arguments.batch_size * 50) == 0:
                log(f'Indexed {count} public papers.')
        if not count:
            raise ValueError('The public corpus is empty.')
        database.set_metadata('corpus_sha256', file_digest(corpus_destination))
    write_json(run_path / 'run_config.json', configuration)
    # Keep a reproducible local rebuild invocation alongside the unchanged launchers.
    (run_path / 'rebuild.sh').write_text(
        '#!/bin/sh\n# file: rebuild.sh\nset -eu\n'
        'ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)\ncd "$ROOT"\n'
        'exec bash models/v0_naive_predictor/run.sh --corpus data/openalex_dataset/works.csv '
        + '--encoder-assets data/openalex_tagger_v3/converted '
        + f'--top-k {arguments.top_k} --decay-per-year {arguments.decay_per_year} '
        + f'--batch-size {arguments.batch_size} --chunk-size {arguments.chunk_size} "$@"\n')
    # Bundle binary dependencies instead of copying a machine-specific virtual environment.
    wheelhouse = run_path / 'wheelhouse'
    wheelhouse.mkdir()
    command = [sys.executable, '-m', 'pip', 'download', '--only-binary=:all:', '--dest', str(wheelhouse),
               '-r', str(run_path / 'models/v0_naive_predictor/remote_requirements.txt')]
    available_wheels = arguments.wheelhouse or (root / 'wheelhouse' if (root / 'wheelhouse').is_dir() else None)
    if available_wheels:
        command += ['--no-index', '--find-links', str(available_wheels.resolve())]
    for option in ['platform', 'python_version', 'implementation', 'abi']:
        value = getattr(arguments, 'target_' + option)
        if value:
            command += ['--' + option.replace('_', '-'), value]
    subprocess.run(command, check = True)
    write_json(run_path / 'build_report.json', {'public_records': count, 'encoder': encoder_kind,
                                               'elapsed_seconds': time.monotonic() - started,
                                               'dependency_version': 'numpy==2.2.6',
                                               'wheel_target': {name: getattr(arguments, 'target_' + name)
                                                                for name in ['platform', 'python_version', 'implementation', 'abi']},
                                               'build_python': platform.python_version(), **memory_report()})
    (run_path / 'RUN_ME.md').write_text(
        '# Portable novelty run\n\n'
        'Copy this entire folder. Use Linux with Python/venv matching the bundled wheels.\n\n'
        '```bash\n'
        'PYTHON=python3 bash models/v0_naive_predictor/remote_run.sh '
        '--submissions /path/subs.csv --texts /path/sub_texts.csv\n'
        '```\n\n'
        'Set PYTHON to your executable name or path. Dependencies install offline into .venv. '
        'Outputs are saved under results/. See models/v0_naive_predictor/README.md for details.\n')
    # Mark the bundle complete after packing all required assets
    (run_path / 'INCOMPLETE').unlink()
    write_json(run_path / 'COMPLETE.json', {'public_records': count, 'encoder': encoder_kind})
    write_manifest(run_path)
    log(f'Portable run ready: {run_path}', 'OK')
    return run_path


# [Main] Parse arguments and start the pipeline
# Entry point
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Build a public reference database and a portable remote bundle.')
    parser.add_argument('--corpus', type = Path, required = True)
    parser.add_argument('--encoder-assets', type = Path)
    parser.add_argument('--results-root', type = Path, default = Path('results'))
    parser.add_argument('--top-k', type = int, default = 20)
    parser.add_argument('--decay-per-year', type = float, default = 0.1)
    parser.add_argument('--batch-size', type = int, default = 8)
    parser.add_argument('--chunk-size', type = int, default = 256)
    parser.add_argument('--wheelhouse', type = Path)
    for option in ['platform', 'python_version', 'implementation', 'abi']:
        parser.add_argument('--target-' + option.replace('_', '-'))
    run(parser.parse_args())

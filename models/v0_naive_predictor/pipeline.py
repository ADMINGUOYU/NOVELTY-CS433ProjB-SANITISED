# file: pipeline.py
# Build a public embedding database and a portable project-root bundle.
# run with `python -m models.v0_naive_predictor.pipeline`

# import for type hinting
from __future__ import annotations

# import libraries
import argparse
import platform
import shlex
from pathlib import Path
import time
from dataset.openalex_dataset.dataset import OpenAlexDataset
from models.v0_naive_predictor.modules.encoder import Encoder
from models.v0_naive_predictor.runtime import create_run, memory_report, write_json
from utility.database import Database
from utility.logging import log
from utility.packer import pack_run, build_wheelhouse, file_digest, write_manifest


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

    asset_relative = 'data/openalex_tagger_v3/converted'
    corpus_relative = 'data/openalex_dataset/works.csv'
    assets = run_path / asset_relative
    corpus_destination = run_path / corpus_relative

    # [PACKING]
    # The packer preserves project paths and places run-specific assets at their configured locations
    remap = {corpus_relative: corpus.resolve(), asset_relative: source_assets.resolve()}
    if corpus.with_suffix('.meta.json').is_file():
        remap['data/openalex_dataset/works.meta.json'] = corpus.with_suffix('.meta.json').resolve()
    pack_run(run_path, 'models/v0_naive_predictor/remote_required_files.txt', project_root = root, remap = remap)
    # [PACKING] ENDs
    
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
    
    # Keep every rebuild setting in its setup section, using portable paths inside this bundle.
    rebuild_settings = {'CORPUS': './data/openalex_dataset/works.csv',
                        'ENCODER_ASSETS': './data/openalex_tagger_v3/converted', 'RESULTS_ROOT': './results',
                        'REQUIREMENTS': './models/v0_naive_predictor/requirements.txt',
                        'DEPENDENCY_WHEELHOUSE': './wheelhouse', 'WHEELHOUSE': './wheelhouse',
                        'TOP_K': arguments.top_k, 'DECAY_PER_YEAR': arguments.decay_per_year,
                        'BATCH_SIZE': arguments.batch_size, 'CHUNK_SIZE': arguments.chunk_size,
                        'TARGET_PLATFORM': arguments.target_platform or '',
                        'TARGET_PYTHON_VERSION': arguments.target_python_version or '',
                        'TARGET_IMPLEMENTATION': arguments.target_implementation or '',
                        'TARGET_ABI': arguments.target_abi or ''}
    # Reuse the local launcher with direct settings, adjusting its root for the bundle top level.
    rebuild = (root / 'models/v0_naive_predictor/run.sh').read_text()
    rebuild = rebuild.replace('# file: run.sh', '# file: rebuild.sh')
    lines = []
    for line in rebuild.splitlines():
        name = line.partition('=')[0]
        if name == 'ROOT':
            line = 'ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"'
        elif name in rebuild_settings:
            line = f'{name}={shlex.quote(str(rebuild_settings[name]))}'
        lines.append(line)
    (run_path / 'rebuild.sh').write_text('\n'.join(lines) + '\n')

    # [WHEELHOUSE]
    # Resolve compatible wheels centrally, including offline and cross-platform targets
    wheel_target = {name: getattr(arguments, 'target_' + name)
                    for name in ['platform', 'python_version', 'implementation', 'abi']}
    build_wheelhouse(run_path, 'models/v0_naive_predictor/remote_requirements.txt',
                     source = arguments.wheelhouse, target = wheel_target, project_root = root)
    # [WHEELHOUSE] ENDs

    write_json(run_path / 'build_report.json', {'public_records': count, 'encoder': encoder_kind,
                                               'elapsed_seconds': time.monotonic() - started,
                                               'dependency_version': 'numpy==2.2.6',
                                               'wheel_target': wheel_target,
                                               'build_python': platform.python_version(), **memory_report()})
    (run_path / 'RUN_ME.md').write_text(
        '# Portable novelty run\n\n'
        'Copy this entire folder. Use Linux with Python/venv matching the bundled wheels.\n\n'
        'Edit the [SETUP] section in models/v0_naive_predictor/remote_run.sh: set PYTHON, '
        'SUBMISSIONS and TEXTS for the destination machine, then run:\n\n'
        '```bash\nbash models/v0_naive_predictor/remote_run.sh\n```\n\n'
        'Dependencies install offline into .venv. Outputs are saved under results/. '
        'Launcher files are editable; other packaged files remain verified. '
        'See models/v0_naive_predictor/README.md for details.\n')
    # Mark the bundle complete after packing all required assets
    (run_path / 'INCOMPLETE').unlink()
    write_json(run_path / 'COMPLETE.json', {'public_records': count, 'encoder': encoder_kind})
    write_manifest(run_path, editable_files = ['rebuild.sh', 'models/v0_naive_predictor/run.sh',
                                               'models/v0_naive_predictor/remote_run.sh',
                                               'models/v0_naive_predictor/experiments/remote_novelty_correlation.sh'])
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

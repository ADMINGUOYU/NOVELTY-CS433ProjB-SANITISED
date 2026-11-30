# file: pipeline.py
# Build a public embedding database and export remote-side bundle
# run with `python -m models.v0_naive_predictor.pipeline`

# import for type hinting
from __future__ import annotations

# import libraries
import argparse
import platform
import math
from pathlib import Path
import time
from dataset.openalex_dataset.dataset import OpenAlexDataset
from models.v0_naive_predictor.modules.encoder import Encoder
from models.v0_naive_predictor.runtime import create_run, memory_report, write_json
from utility.database import Database
from utility.logging import log
from utility.packer import pack_run, build_wheelhouse, file_digest, files_by_extension, write_manifest


# [Function] Run the pipeline
def run(arguments: argparse.Namespace) -> Path:

    # Root resolution is identical in the repository and in a copied run-results folder.
    root = Path(__file__).resolve().parents[2]

    # Validate arguments
    if min(arguments.batch_size, arguments.chunk_size, arguments.remote_batch_size, arguments.remote_chunk_size) < 1:
        raise ValueError('Batch and chunk sizes must be positive.')
    # This value configures remote retrieval and must match the shared database API.
    if not 1 <= arguments.top_k <= 10000:
        raise ValueError('Remote top-k must be between 1 and 10000.')
    if not math.isfinite(arguments.decay_per_year) or arguments.decay_per_year < 0:
        raise ValueError('Annual decay must be finite and non-negative.')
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

    # [PACKING] (you can do this at first)
    # The packer preserves project paths and places run-specific assets at their configured locations
    remap = {corpus_relative: corpus.resolve(), asset_relative: source_assets.resolve()}
    if corpus.with_suffix('.meta.json').is_file():
        remap['data/openalex_dataset/works.meta.json'] = corpus.with_suffix('.meta.json').resolve()
    pack_run(run_path, 'models/v0_naive_predictor/remote_required_files.txt', project_root = root, remap = remap)
    # [PACKING] ENDs
    
    # create the encoder
    encoder = Encoder(assets, backend = 'tensorflow', device = arguments.device)
    
    # run configuration
    configuration = {'schema_version': 1, 'encoder': encoder_kind, 'encoder_assets': asset_relative,
                     'database': 'data/reference_database/embeddings.sqlite', 'top_k': arguments.top_k,
                     'decay_per_year': arguments.decay_per_year, 'batch_size': arguments.remote_batch_size,
                     'chunk_size': arguments.remote_chunk_size, 'corpus': 'data/openalex_dataset/works.csv'}
    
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
    
    # [WHEELHOUSE]
    # Resolve compatible wheels centrally, including offline and cross-platform targets
    wheel_target = {name: getattr(arguments, 'target_' + name)
                    for name in ['platform', 'python_version', 'implementation', 'abi']}
    build_wheelhouse(run_path, 'models/v0_naive_predictor/remote_requirements.txt',
                     source = arguments.wheelhouse, target = wheel_target, project_root = root)
    # [WHEELHOUSE] ENDs

    # [FINISHING] write a build report and mark the bundle complete
    write_json(run_path / 'build_report.json', {'public_records': count, 'encoder': encoder_kind,
                                               'elapsed_seconds': time.monotonic() - started,
                                               'local_backend': 'tensorflow', 'tensorflow_version': encoder.graph.version,
                                               'local_device': arguments.device, 'local_batch_size': arguments.batch_size,
                                               'local_chunk_size': arguments.chunk_size,
                                               'wheel_target': wheel_target,
                                               'build_python': platform.python_version(), **memory_report()})
    # [FINISHING] adds completion flag
    (run_path / 'INCOMPLETE').unlink()
    write_json(run_path / 'COMPLETE.json', {'public_records': count, 'encoder': encoder_kind})
    # [FINISHING] write the bundle manifest
    # NOTE: important, do this at last (SHA calculation of package)
    write_manifest(run_path, editable_files = files_by_extension(run_path, '.sh'))
    # [FINISHING] ENDs
    
    log(f'Artifacts ready: {run_path}', 'OK')
    return run_path


# [Main] Parse arguments and start the pipeline
# Entry point
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'v0_naive_predictor local')
    parser.add_argument('--corpus', type = Path, required = True)
    parser.add_argument('--encoder-assets', type = Path)
    parser.add_argument('--results-root', type = Path, default = Path('results'))
    parser.add_argument('--top-k', type = int, default = 20)
    parser.add_argument('--decay-per-year', type = float, default = 0.1)
    parser.add_argument('--device', default = '/GPU:0')
    parser.add_argument('--batch-size', type = int, default = 32)
    parser.add_argument('--chunk-size', type = int, default = 256)
    parser.add_argument('--remote-batch-size', type = int, default = 8)
    parser.add_argument('--remote-chunk-size', type = int, default = 256)
    parser.add_argument('--wheelhouse', type = Path)
    for option in ['platform', 'python_version', 'implementation', 'abi']:
        parser.add_argument('--target-' + option.replace('_', '-'))
    run(parser.parse_args())

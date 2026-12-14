# file: pipeline.py
# Build a public embedding dictionary and package the remote training pipeline
# run with `python -m models.v5_emb_predictor_with_time.pipeline`

# for type hinting
from __future__ import annotations

# [SETUP] ====================================
# the source of the intake knowledge-base dataset
# NOTE: configure this if you wanna switch to the cleaned version
CORPUS = './data/openalex_dataset/works.csv'

# encoder selection
ENCODER = 'sentence_transformers'
# NOTE: below is predefine setup, which one to use depends on 'ENCODER' above
OPENALEX_ASSETS = './data/openalex_tagger_v3/converted_torch'
SENTENCE_MODEL = 'sentence-transformers/all-mpnet-base-v2'

# output root directory for the results
# YOU DON'T NEED TO CHANGE THIS
RESULTS_ROOT = './results'

# [FOR REMOTE] dictionary (knowledge-base) retrieval top-k TODO: do not inherit on remote
TOP_K = 10

# [FOR REMOTE] minimum prior context for each submission to be eligible for retrieval TODO: do not inherit on remote
MIN_PRIOR = 50

# [FOR LOCAL] dataset batch size
BATCH_SIZE = 32

# [FOR LOCAL and REMOTE] chunk size for database writes TODO: do not inherit on remote
CHUNK_SIZE = 256

# [FOR LOCAL] device to run the encoder on (cpu or cuda)
DEVICE = 'cuda'

# [FOR LOACL] HF / transformers model cache directory
CACHE_PATH = './data/cache'
# ============================================

# import libraries
import argparse
import csv
import json
from pathlib import Path
import re
import time
from dataset.dataset import CSVDataset
from models.v5_emb_predictor_with_time.modules.encoder import Encoder
from models.v5_emb_predictor_with_time.runtime import create_run, write_json
from utility.database import Database
from utility.dates import date_string
from utility.logging import log
from utility.packer import pack_run, build_wheelhouse, file_digest, files_by_extension, write_manifest


# [Function] Build the date-indexed public dictionary and remote run assets
def run(args: argparse.Namespace) -> Path:

    # [SETUP] Initialise the run environment
    root = Path(__file__).resolve().parents[2]
    if args.encoder not in ('openalex_tagger_v3', 'sentence_transformers'):
        raise ValueError('Encoder must be openalex_tagger_v3 or sentence_transformers.')
    if not 1 <= args.top_k <= 10000 or args.min_prior < 1 or min(args.batch_size, args.chunk_size) < 1:
        raise ValueError('Invalid retrieval, minimum-prior or batching setting.')
    corpus = args.corpus.resolve()
    if not corpus.is_file():
        raise FileNotFoundError(corpus)
    # create output artifacts' directory
    output = create_run(args.results_root, 'local')
    started = time.monotonic()
    # define some hard coded paths
    encoder_relative = 'data/v5_emb_predictor_with_time/encoder'
    database_relative = 'data/reference_database/embeddings.sqlite'
    corpus_relative = 'data/openalex_dataset/works.csv'
    cache = root / args.cache
    source_assets = args.openalex_assets.resolve()
    if args.encoder == 'openalex_tagger_v3' and not (source_assets / 'encoder.pt').is_file():
        raise FileNotFoundError(f'Converted OpenAlex Torch weights are missing from {source_assets}.')

    # [PACKING] Copy the corpus and encoder assets into the run bundle
    remap = {corpus_relative: corpus}
    if corpus.with_suffix('.meta.json').is_file():
        remap['data/openalex_dataset/works.meta.json'] = corpus.with_suffix('.meta.json')
    # NOTE: encoder assets for OpenAlex Tagger
    # NOTE: for Sentence Transformers, saved in next part "CREATE ENCODER"
    if args.encoder == 'openalex_tagger_v3':
        for name in ('encoder.pt', 'vocabulary.json', 'verification.json'):
            remap[f'{encoder_relative}/{name}'] = source_assets / name
    pack_run(output, 'models/v5_emb_predictor_with_time/remote_required_files.txt',
             project_root = root, remap = remap)
    # [PACKING] ENDs

    # [CREATE ENCODER] Load or download the selected encoder,
    # then keep a local Sentence Transformers snapshot in the bundle
    if args.encoder == 'sentence_transformers':
        encoder = Encoder(args.encoder, args.sentence_model, device = args.device, cache = cache)
        # save a copy to the run bundle and load
        encoder.model.save(str(output / encoder_relative))
        encoder = Encoder(args.encoder, output / encoder_relative, device = args.device, cache = cache)
        encoder_info = {'name': args.encoder, 'model': args.sentence_model, 'dimension': encoder.dimension,
                        'snapshot': encoder_relative, 'input': 'title + period + abstract'}
    else:
        encoder = Encoder(args.encoder, output / encoder_relative, device = args.device)
        encoder_info = {'name': args.encoder, 'dimension': encoder.dimension, 'assets': encoder_relative,
                        'input': 'title and abstract only; empty journal metadata; Journal document type',
                        'encoder_sha256': file_digest(output / encoder_relative / 'encoder.pt'),
                        'vocabulary_sha256': file_digest(output / encoder_relative / 'vocabulary.json')}
    # [CREATE ENCODER] ENDs


    # [ACTUAL PIPELINE] Build the date-indexed public dictionary (retrieval dictionary / knowledge-base)
    # Index valid public papers in bounded batches;
    # NOTE: dates are required for strict prior-art retrieval
    database_path = output / database_relative
    counts = {'indexed': 0, 'missing_date': 0, 'missing_title': 0, 'duplicate_id': 0}
    seen = set()
    with Database(database_path, chunk_size = args.chunk_size) as database, \
         (output / 'excluded_publications.csv').open('w', encoding = 'utf-8', newline = '') as excluded:
        writer = csv.writer(excluded)
        writer.writerow(['id', 'reason'])
        database.set_metadata('public_only', True)
        database.set_metadata('encoder', encoder_info)
        # iterate through the corpus in batches,
        # validate and encode each record,
        # and add to the database
        for batch_number, batch in enumerate(CSVDataset(corpus).batches(args.batch_size), start = 1):
            eligible = []

            # iterate through the batch to validate each record
            for record in batch:
                identifier = record.get('openalex_id', record.get('id', '')).strip()
                title = re.sub(r'\s+', ' ', record.get('title', '')).strip()

                # NOTE: we must get a valid publication date !!!
                try:
                    publication_date = date_string(record.get('publication_date', ''))
                # NOTE: otherwise, we skip this bad entry
                except (ValueError, TypeError):
                    writer.writerow([identifier, 'missing_or_invalid_date'])
                    counts['missing_date'] += 1
                    continue

                # we skip records with missing title or duplicate/empty id
                if not identifier or identifier in seen:
                    writer.writerow([identifier, 'duplicate_or_empty_id'])
                    counts['duplicate_id'] += 1
                    continue
                if not title:
                    writer.writerow([identifier, 'missing_title'])
                    counts['missing_title'] += 1
                    continue

                # add the valid record to the eligible list for encoding and indexing
                seen.add(identifier)
                eligible.append({**record, 'id': identifier, 'title': title,
                                 'abstract': record.get('abstract', ''), 'publication_date': publication_date})
            
            # after scanning, process the eligible records in this batch
            # and add to the database
            if eligible:
                for record, vector in zip(eligible, encoder.encode(eligible)):
                    # add to database
                    database.add_entry(record['id'], vector, record['publication_date'],
                                       attributes = {'title': record['title']})
                    counts['indexed'] += 1
                # flush the database to disk after each batch
                database.flush()

            # progress printing
            if batch_number % 100 == 0:
                log(f'Indexed {counts["indexed"]:,} public papers.')

        # finalise the database and store metadata
        if not counts['indexed']:
            raise ValueError('No dated public papers were added to the dictionary.')
        database.set_metadata('corpus_sha256', file_digest(corpus))
        database.set_metadata('encoder_fingerprint', json.dumps(encoder_info, sort_keys = True))
    # [ACTUAL PIPELINE] ENDs


    # [POST-RUN-PACKING]
    # Store settings needed by the remote process and build its offline dependency wheels
    configuration = {'encoder': encoder_info, 'database': database_relative, 'top_k': args.top_k,
                     'min_prior': args.min_prior, 'chunk_size': args.chunk_size,
                     'date_policy': 'submission-year start; only strictly earlier public papers are eligible',
                     'corpus': corpus_relative}
    write_json(output / 'run_config.json', configuration)
    write_json(output / 'dictionary_report.json', {**counts, 'elapsed_seconds': time.monotonic() - started})
    # Build the wheelhouse for the remote process to run without internet access
    # NOTE: if cross platform, then use with care
    build_wheelhouse(output, 'models/v5_emb_predictor_with_time/remote_requirements.txt',
                     source = args.wheelhouse,
                     target = {name: getattr(args, 'target_' + name) for name in
                               ('platform', 'python_version', 'implementation', 'abi')},
                     project_root = root)
    # mark the run as complete and write the manifest
    # NOTE: manifest would contain the SHA of the packed file to upkeep integrity
    # NOTE: in case you do need to modify the files that is not meant to be modified
    #       hack './utility/packer.py' -> def verify_manifest(root: Path) -> None function
    #       to let it directly return
    (output / 'INCOMPLETE').unlink()
    write_json(output / 'COMPLETE.json', {'public_records': counts['indexed'], 'encoder': args.encoder})
    write_manifest(output, editable_files = files_by_extension(output, '.sh'))
    log(f'Portable bundle complete: {output}', 'OK')
    # [POST-RUN-PACKING] ENDs

    # this is the output path
    return output


# [Main] Parse local dictionary and packaging settings
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description = 'LOCAL pipeline - embedding predictor with temporal embeddings'
    )
    parser.add_argument('--corpus', type = Path, default = Path(CORPUS))
    parser.add_argument('--encoder', default = ENCODER)
    parser.add_argument('--openalex-assets', type = Path, default = Path(OPENALEX_ASSETS))
    parser.add_argument('--sentence-model', default = SENTENCE_MODEL)
    parser.add_argument('--results-root', type = Path, default = Path(RESULTS_ROOT))
    parser.add_argument('--top-k', type = int, default = TOP_K)
    parser.add_argument('--min-prior', type = int, default = MIN_PRIOR)
    parser.add_argument('--batch-size', type = int, default = BATCH_SIZE)
    parser.add_argument('--chunk-size', type = int, default = CHUNK_SIZE)
    parser.add_argument('--device', default = DEVICE)

    # HF / transformers model cache directory
    parser.add_argument('--cache', type = Path, default = CACHE_PATH)

    # for cross-platform wheelhouse building
    parser.add_argument('--wheelhouse', type = Path)
    for option in ('platform', 'python-version', 'implementation', 'abi'):
        parser.add_argument('--target-' + option)
    run(parser.parse_args())

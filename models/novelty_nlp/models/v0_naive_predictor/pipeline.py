# file: pipeline.py
# Build the OpenAlex dictionary and score PeerRead manuscripts in one local run
# run with `python -m models.novelty_nlp.models.v0_naive_predictor.pipeline`

from __future__ import annotations

# [SETUP] ====================================
# Inputs and pretrained weights
CORPUS = './data/novelty_nlp/openalex_dataset/works.csv'
SUBMISSIONS = './data/novelty_nlp/peerread/submissions.csv'
ENCODER_ASSETS = './data/novelty_nlp/openalex_tagger_v3'
RESULTS_ROOT = './results'

# Retrieval and approximate dating policy for PeerRead's missing submission dates
TOP_K = 20
DECAY_PER_YEAR = 0.1
SCORING_METHOD = 'time_decay_sum'
DATE_POLICY = 'venue_year_start'
DOC_TYPE = 'Journal'

# Execution settings; no thread or process memory limits
DEVICE = 'cuda'
BATCH_SIZE = 16
CHUNK_SIZE = 256
# ============================================

# import libraries
import argparse
from collections import Counter
import csv
from datetime import date
import json
import math
from pathlib import Path
import re
import time
import numpy as np
from scipy.stats import pearsonr, spearmanr
from models.novelty_nlp.dataset.openalex_dataset.dataset import OpenAlexDataset
from models.novelty_nlp.dataset.peerread.dataset import PeerReadDataset
from models.novelty_nlp.modules.encoder import Encoder
from models.novelty_nlp.modules.runtime import create_run, write_json
from models.novelty_nlp.models.v0_naive_predictor.network import NoveltyPredictor
from utility.database import Database
from utility.dates import date_string
from utility.logging import log
from utility.packer import file_digest


# [Function] Build prior art, then score queries without inserting them into the database
def run(args: argparse.Namespace) -> Path:
    if min(args.batch_size, args.chunk_size) < 1:
        raise ValueError('Batch and chunk sizes must be positive.')
    if not 1 <= args.top_k <= 10000 or not math.isfinite(args.decay_per_year) or args.decay_per_year < 0:
        raise ValueError('Invalid retrieval or decay settings.')
    if args.date_policy not in ('venue_year_start', 'require_exact'):
        raise ValueError('Unknown query dating policy.')
    submissions = list(PeerReadDataset(args.submissions))
    if not submissions or len({row['id'] for row in submissions}) != len(submissions):
        raise ValueError('Submissions must be non-empty with unique manuscript IDs.')
    # Resolve dates explicitly without changing the source publication_date field.
    for row in submissions:
        if row['publication_date']:
            row['reference_date'] = date_string(row['publication_date'])
            row['date_source'] = 'publication_date'
        elif args.date_policy == 'venue_year_start':
            row['reference_date'] = date(row['venue_year'], 1, 1).isoformat()
            row['date_source'] = 'venue_year_start_approximation'
        else:
            raise ValueError(f'Exact date missing for {row["id"]}; choose venue_year_start explicitly.')
    query_titles = {re.sub(r'\W+', '', row['title'].casefold()) for row in submissions if row['title'].strip()}
    out = create_run(args.results_root, 'v0_naive_predictor')
    started = time.monotonic()
    # Record inputs and model identity; this local run has no packing or remote dependency setup.
    config = {**vars(args), 'corpus_sha256': file_digest(args.corpus),
              'submissions_sha256': file_digest(args.submissions),
              'encoder_sha256': file_digest(args.encoder_assets / 'encoder.pt'),
              'vocabulary_sha256': file_digest(args.encoder_assets / 'vocabulary.json'),
              'date_note': 'Venue-year start is an approximate retrieval cutoff and decay reference, not a known submission date.'}
    write_json(out / 'run_config.json', config)
    encoder = Encoder(args.encoder_assets, device = args.device, doc_type = args.doc_type)
    counts = Counter()
    seen = set()
    with Database(out / 'reference_database.sqlite', chunk_size = args.chunk_size) as database, \
         (out / 'excluded_records.csv').open('w', encoding = 'utf-8', newline = '') as excluded:
        audit = csv.writer(excluded)
        audit.writerow(['source', 'id', 'reason'])
        database.set_metadata('encoder_sha256', config['encoder_sha256'])
        database.set_metadata('public_only', True)
        # Use works.csv directly; retain its available text, but exclude known query-title matches.
        for batch in OpenAlexDataset(args.corpus).batches(args.batch_size):
            eligible = []
            for row in batch:
                reason = ''
                title = re.sub(r'\W+', '', row['title'].casefold())
                if row['id'] in seen:
                    reason = 'duplicate_id'
                elif not title:
                    reason = 'missing_title'
                elif title in query_titles:
                    reason = 'query_title_match'
                if reason:
                    audit.writerow(['openalex', row['id'], reason])
                    counts[reason] += 1
                    continue
                seen.add(row['id'])
                eligible.append(row)
            for row, vector in zip(eligible, encoder.encode(eligible)):
                database.add_entry(row['id'], vector, row['publication_date'],
                                   attributes = {'title': row['title'], 'journal': row['journal']})
                counts['corpus_records'] += 1
            database.flush()
            if counts['corpus_records'] and counts['corpus_records'] % (args.batch_size * 25) == 0:
                log(f'Indexed {counts["corpus_records"]} OpenAlex papers.')
        if not len(database):
            raise ValueError('No eligible dictionary papers remain.')
        log(f'Dictionary complete: {len(database)} papers.')
        predictor = NoveltyPredictor(database, args.top_k, args.decay_per_year, args.scoring_method)
        fields = ['id', 'subset', 'split', 'publication_date', 'reference_date', 'date_source', 'ORIGINALITY',
                  'novelty_score', 'familiarity', 'prior_count', 'status']
        predictions, identifiers, vectors_saved, labels = [], [], [], []
        with (out / 'predictions.csv').open('w', encoding = 'utf-8', newline = '') as stream, \
             (out / 'neighbours.jsonl').open('w', encoding = 'utf-8') as evidence:
            writer = csv.DictWriter(stream, fieldnames = fields)
            writer.writeheader()
            for start in range(0, len(submissions), args.batch_size):
                batch = submissions[start:start + args.batch_size]
                eligible = []
                for row in batch:
                    if not row['title'].strip() or not row['abstract'].strip():
                        audit.writerow(['peerread', row['id'], 'missing_title_or_abstract'])
                        counts['incomplete_submissions'] += 1
                        writer.writerow({key: row.get(key) for key in fields[:7]} | {'status': 'missing_title_or_abstract'})
                    else:
                        eligible.append(row)
                for row, vector in zip(eligible, encoder.encode(eligible)):
                    prediction, neighbours = predictor.predict(row, vector)
                    prediction.update({key: row[key] for key in ('subset', 'split', 'publication_date', 'date_source', 'ORIGINALITY')})
                    writer.writerow(prediction)
                    predictions.append(prediction)
                    evidence.write(json.dumps({'id': row['id'], 'reference_date': row['reference_date'], 'neighbours': neighbours}) + '\n')
                    identifiers.append(row['id'])
                    vectors_saved.append(vector)
                    labels.append(row['ORIGINALITY'] if row['ORIGINALITY'] is not None else np.nan)
                log(f'Processed {min(start + args.batch_size, len(submissions))}/{len(submissions)} PeerRead manuscripts.')
        if not predictions:
            raise ValueError('No submissions have usable title and abstract text.')
        np.savez_compressed(out / 'submission_embeddings.npz', id = np.asarray(identifiers),
                            embeddings = np.stack(vectors_saved), ORIGINALITY = np.asarray(labels))

    # Labels are consulted only for descriptive evaluation, never for retrieval or encoding.
    metrics = []
    groups = [('all', predictions)]
    groups += [(subset, [row for row in predictions if row['subset'] == subset]) for subset in sorted({row['subset'] for row in predictions})]
    groups += [(f'split:{split}', [row for row in predictions if row['split'] == split]) for split in sorted({row['split'] for row in predictions})]
    for group, rows in groups:
        paired = [row for row in rows if row['ORIGINALITY'] is not None and math.isfinite(row['ORIGINALITY']) and row['status'] == 'ok']
        x = np.asarray([row['novelty_score'] for row in paired])
        y = np.asarray([row['ORIGINALITY'] for row in paired])
        valid = len(paired) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0
        metrics.append({'group': group, 'records': len(rows), 'paired_records': len(paired),
                        'pearson': float(pearsonr(x, y).statistic) if valid else None,
                        'spearman': float(spearmanr(x, y).statistic) if valid else None})
    write_json(out / 'metrics.json', {'groups': metrics, 'counts': dict(counts),
                                    'scored_records': len(predictions),
                                    'no_prior_art': sum(row['status'] == 'no_prior_art' for row in predictions),
                                    'interpretation': 'Uncalibrated novelty index, not a reviewer-scale prediction. ORIGINALITY is the experimental novelty proxy; pooled correlations can reflect venue differences.'})
    write_json(out / 'COMPLETE.json', {'records': len(predictions), 'elapsed_seconds': time.monotonic() - started})
    (out / 'INCOMPLETE').unlink()
    log(f'Local pipeline complete: {out}', 'OK')
    return out


# [Main] Parse setup values and run both stages
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Build OpenAlex prior art and score PeerRead locally.')
    for name, value in (('corpus', CORPUS), ('submissions', SUBMISSIONS), ('encoder_assets', ENCODER_ASSETS), ('results_root', RESULTS_ROOT)):
        parser.add_argument('--' + name.replace('_', '-'), type = Path, default = Path(value))
    parser.add_argument('--top-k', type = int, default = TOP_K)
    parser.add_argument('--decay-per-year', type = float, default = DECAY_PER_YEAR)
    parser.add_argument('--scoring-method', choices = ('time_decay_sum', 'similarity_sum', 'max_similarity'), default = SCORING_METHOD)
    parser.add_argument('--date-policy', choices = ('venue_year_start', 'require_exact'), default = DATE_POLICY)
    parser.add_argument('--doc-type', default = DOC_TYPE)
    parser.add_argument('--device', default = DEVICE)
    parser.add_argument('--batch-size', type = int, default = BATCH_SIZE)
    parser.add_argument('--chunk-size', type = int, default = CHUNK_SIZE)
    run(parser.parse_args())

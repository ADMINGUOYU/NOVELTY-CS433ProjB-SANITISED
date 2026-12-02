# file: build_dictionary.py
# Build this variant's public dictionary and cache retrieved embedding sequences
# run with `python -m models.novelty_nlp.models.v0_naive_emb_predictor.build_dictionary`

from __future__ import annotations

# [SETUP] ====================================
# Corpus, manuscripts and the frozen encoder; works.csv is the default corpus
CORPUS = './data/novelty_nlp/openalex_dataset/works.csv'
SUBMISSIONS = './data/novelty_nlp/peerread/submissions.csv'
ENCODER_ASSETS = './data/novelty_nlp/openalex_tagger_v3'
RESULTS_ROOT = './results'

# Retrieval and metadata conventions
TOP_K = 10
DATE_POLICY = 'venue_year_start'
DOC_TYPE = 'Journal'

# Execution settings; no imposed thread or memory restrictions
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
from pathlib import Path
import re
import numpy as np
import pandas as pd
from models.novelty_nlp.dataset.openalex_dataset.dataset import OpenAlexDataset
from models.novelty_nlp.dataset.peerread.dataset import PeerReadDataset
from models.novelty_nlp.modules.encoder import Encoder
from models.novelty_nlp.modules.runtime import create_run, write_json
from utility.database import Database
from utility.dates import date_string
from utility.logging import log
from utility.packer import file_digest


# [Function] Build an independent dictionary and retain the actual neighbour vectors
def build(args: argparse.Namespace, out: Path, encoder = None, encoder_provenance: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Return query embeddings, padded neighbour embeddings, valid-neighbour masks and manuscript rows.
    """
    if not 1 <= args.top_k <= 10000 or min(args.batch_size, args.chunk_size) < 1:
        raise ValueError('Invalid retrieval or batch configuration.')
    if args.date_policy not in ('venue_year_start', 'require_exact'):
        raise ValueError('Unknown query dating policy.')
    submissions = list(PeerReadDataset(args.submissions))
    if not submissions or len({row['id'] for row in submissions}) != len(submissions):
        raise ValueError('PeerRead must contain unique manuscript IDs and at least one row.')
    query_titles = {re.sub(r'\W+', '', row['title'].casefold()) for row in submissions if row['title'].strip()}
    # Preserve missing source dates; the retrieval reference is explicitly labelled as approximate.
    for row in submissions:
        if row['publication_date']:
            row['reference_date'] = date_string(row['publication_date'])
            row['date_source'] = 'publication_date'
        elif args.date_policy == 'venue_year_start':
            row['reference_date'] = date(row['venue_year'], 1, 1).isoformat()
            row['date_source'] = 'venue_year_start_approximation'
        else:
            raise ValueError(f'Exact date missing for {row["id"]}.')
    # An injected encoder supplies both corpus and query vectors in one embedding space.
    if encoder is None:
        encoder = Encoder(args.encoder_assets, device = args.device, doc_type = args.doc_type)
        encoder_provenance = {'encoder_assets': str(args.encoder_assets),
                              'encoder_sha256': file_digest(args.encoder_assets / 'encoder.pt'),
                              'vocabulary_sha256': file_digest(args.encoder_assets / 'vocabulary.json')}
    elif not encoder_provenance:
        raise ValueError('A replacement encoder requires provenance.')
    write_json(out / 'input_provenance.json', {
        'corpus': str(args.corpus), 'submissions': str(args.submissions),
        'corpus_sha256': file_digest(args.corpus), 'submissions_sha256': file_digest(args.submissions),
        **encoder_provenance})
    counts, seen = Counter(), set()
    queries, contexts, masks, identities, dates, similarities, ages, metadata = [], [], [], [], [], [], [], []
    with Database(out / 'reference_database.sqlite', chunk_size = args.chunk_size) as database, \
         (out / 'excluded_records.csv').open('w', encoding = 'utf-8', newline = '') as excluded:
        writer = csv.writer(excluded)
        writer.writerow(['source', 'id', 'reason'])
        database.set_metadata('public_only', True)
        for name, value in encoder_provenance.items():
            database.set_metadata(name, value)
        # Exclude every known query title, including held-out manuscripts, without using ratings.
        for batch_number, batch in enumerate(OpenAlexDataset(args.corpus).batches(args.batch_size), start = 1):
            eligible = []
            for row in batch:
                title = re.sub(r'\W+', '', row['title'].casefold())
                reason = 'duplicate_id' if row['id'] in seen else 'missing_title' if not title else 'query_title_match' if title in query_titles else ''
                if reason:
                    writer.writerow(['openalex', row['id'], reason])
                    counts[reason] += 1
                    continue
                seen.add(row['id'])
                eligible.append(row)
            for row, vector in zip(eligible, encoder.encode(eligible)):
                database.add_entry(row['id'], vector, row['publication_date'],
                                   attributes = {'title': row['title'], 'journal': row['journal']})
                counts['corpus_records'] += 1
            database.flush()
            if batch_number % 25 == 0:
                log(f'Indexed {counts["corpus_records"]} public papers.')
        if not len(database):
            raise ValueError('The dictionary is empty after exclusions.')
        log(f'Dictionary complete: {len(database)} public papers.')
        with (out / 'neighbours.jsonl').open('w', encoding = 'utf-8') as evidence:
            for start in range(0, len(submissions), args.batch_size):
                eligible = []
                for row in submissions[start:start + args.batch_size]:
                    reason = ''
                    if not row['title'].strip() or not row['abstract'].strip():
                        reason = 'missing_title_or_abstract'
                    elif row['ORIGINALITY'] is None or not np.isfinite(row['ORIGINALITY']):
                        reason = 'missing_originality'
                    if reason:
                        writer.writerow(['peerread', row['id'], reason])
                        counts[reason] += 1
                    else:
                        eligible.append(row)
                for row, query in zip(eligible, encoder.encode(eligible)):
                    neighbours = database.query(query, top_k = args.top_k, before = row['reference_date'], exclude_id = row['id'])
                    for rank, item in enumerate(neighbours, start = 1):
                        item['similarity_rank'] = rank
                    neighbours.sort(key = lambda item: (item['publication_date'], item['id']))
                    context = np.zeros((args.top_k, encoder.dimension), dtype = np.float32)
                    mask = np.zeros(args.top_k, dtype = bool)
                    ids, when = [''] * args.top_k, [''] * args.top_k
                    cosine = np.zeros(args.top_k, dtype = np.float32)
                    age = np.zeros(args.top_k, dtype = np.float32)
                    for index, item in enumerate(neighbours):
                        elapsed = (date.fromisoformat(row['reference_date']) - date.fromisoformat(item['publication_date'])).days / 365.0
                        if elapsed <= 0:
                            raise ValueError('Retrieval returned a non-prior paper.')
                        context[index] = database.get_entry(item['id'])['primary']
                        mask[index], ids[index], when[index] = True, item['id'], item['publication_date']
                        cosine[index], age[index] = item['value'], elapsed
                        item['age_years'] = elapsed
                    evidence.write(json.dumps({'id': row['id'], 'reference_date': row['reference_date'], 'neighbours': neighbours}) + '\n')
                    queries.append(query)
                    contexts.append(context)
                    masks.append(mask)
                    identities.append(ids)
                    dates.append(when)
                    similarities.append(cosine)
                    ages.append(age)
                    fields = ('id', 'title', 'subset', 'split', 'publication_date', 'reference_date', 'date_source', 'ORIGINALITY')
                    metadata.append({**{key: row[key] for key in fields}, 'prior_count': len(neighbours),
                                     'group': re.sub(r'\W+', '', row['title'].casefold()) or row['id']})
                    counts['no_prior_art'] += not bool(neighbours)
                log(f'Retrieved context for {len(queries)} manuscripts.')
    if not queries:
        raise ValueError('No labelled manuscripts with usable text remain.')
    query_array, context_array, mask_array = np.stack(queries), np.stack(contexts), np.stack(masks)
    rows = pd.DataFrame(metadata)
    rows.to_csv(out / 'manuscripts.csv', index = False)
    # Store original encoder vectors, alignment and temporal evidence for future comparisons.
    np.savez_compressed(out / 'retrieved_embeddings.npz', id = rows['id'].to_numpy(dtype = str),
                        query = query_array, neighbours = context_array, mask = mask_array,
                        neighbour_id = np.asarray(identities), publication_date = np.asarray(dates),
                        cosine = np.stack(similarities), age_years = np.stack(ages),
                        ORIGINALITY = rows['ORIGINALITY'].to_numpy(dtype = float))
    write_json(out / 'dictionary_report.json', dict(counts))
    return query_array, context_array, mask_array, rows


# [Main] Optional standalone dictionary preparation; the main pipeline calls build directly
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Build the embedding-context dictionary and retrieve PeerRead sequences.')
    for name, value in [('corpus', CORPUS), ('submissions', SUBMISSIONS), ('encoder_assets', ENCODER_ASSETS), ('results_root', RESULTS_ROOT)]:
        parser.add_argument('--' + name.replace('_', '-'), type = Path, default = Path(value))
    for name, value in [('top_k', TOP_K), ('date_policy', DATE_POLICY), ('doc_type', DOC_TYPE), ('device', DEVICE), ('batch_size', BATCH_SIZE), ('chunk_size', CHUNK_SIZE)]:
        parser.add_argument('--' + name.replace('_', '-'), type = type(value), default = value)
    args = parser.parse_args()
    out = create_run(args.results_root, 'v0_naive_emb_predictor', 'dictionary')
    write_json(out / 'run_config.json', vars(args))
    _, _, _, rows = build(args, out)
    write_json(out / 'COMPLETE.json', {'stage': 'dictionary_only', 'records': len(rows)})
    (out / 'INCOMPLETE').unlink()
    log(f'Dictionary preparation complete: {out}', 'OK')

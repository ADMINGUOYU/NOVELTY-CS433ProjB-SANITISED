# file: retrieval_audit.py
# Audit dictionary coverage, inspect neighbours and test retrieved versus random context
# run with `python -m models.novelty_nlp.models.v0_naive_emb_predictor.experiments.retrieval_audit`

from __future__ import annotations

# [SETUP] ====================================
# Frozen retrieval evidence and original datasets
SOURCE_RUN = './results/novelty_nlp/v0_naive_emb_predictor/experiments/specter2/<your run>'
SUBMISSIONS = './data/novelty_nlp/peerread/submissions.csv'
PEERREAD_RAW = './data/novelty_nlp/peerread/raw'
REFERENCE_CACHE = './data/novelty_nlp/cache/peerread_references'
RESULTS_ROOT = './results'

# Fixed diagnostic protocol; original manuscript folds are reused
SEED = 433
COMPONENTS = 32
RIDGE_ALPHA = 100.0
RANDOM_DRAWS = 10
AUDIT_PER_EXTREME = 5
DOWNLOAD_WORKERS = 6
# ============================================

# import libraries
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import html
import json
from pathlib import Path
import re
import sqlite3
from urllib.error import HTTPError
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from models.novelty_nlp.dataset.peerread.dataset import PeerReadDataset
from models.novelty_nlp.dataset.peerread.get_peerread import fetch
from models.novelty_nlp.modules.evaluation import metrics
from models.novelty_nlp.modules.runtime import create_run, write_json
from utility.logging import log
from utility.packer import file_digest


# [Main] Run each diagnostic in sequence and keep its evidence in one result folder
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Audit a completed retrieval dictionary and evaluate simple context controls.')
    for name, value in [('source_run', SOURCE_RUN), ('submissions', SUBMISSIONS), ('peerread_raw', PEERREAD_RAW),
                         ('reference_cache', REFERENCE_CACHE), ('results_root', RESULTS_ROOT)]:
        parser.add_argument('--' + name.replace('_', '-'), type = Path, default = Path(value))
    for name, value in [('seed', SEED), ('components', COMPONENTS), ('ridge_alpha', RIDGE_ALPHA),
                         ('random_draws', RANDOM_DRAWS), ('audit_per_extreme', AUDIT_PER_EXTREME), ('download_workers', DOWNLOAD_WORKERS)]:
        parser.add_argument('--' + name.replace('_', '-'), type = type(value), default = value)
    args = parser.parse_args()
    if min(args.components, args.random_draws, args.audit_per_extreme, args.download_workers) < 1 or args.seed < 0 or not np.isfinite(args.ridge_alpha) or args.ridge_alpha <= 0:
        raise ValueError('Invalid audit settings.')
    if not (args.source_run / 'COMPLETE.json').is_file():
        raise ValueError('A completed embedding-context run is required.')
    provenance = json.loads((args.source_run / 'input_provenance.json').read_text())
    if provenance['submissions_sha256'] != file_digest(args.submissions):
        raise ValueError('Submission data differs from the source run.')
    source = {row['id']: row for row in PeerReadDataset(args.submissions)}
    rows = pd.read_csv(args.source_run / 'manuscripts.csv', keep_default_na = False)
    folds = pd.read_csv(args.source_run / 'folds.csv')
    with np.load(args.source_run / 'retrieved_embeddings.npz', allow_pickle = False) as cache:
        ids, query, context, mask = cache['id'], cache['query'], cache['neighbours'], cache['mask']
        neighbour_ids, cosine = cache['neighbour_id'], cache['cosine']
    if not np.array_equal(ids, rows['id']) or not np.isfinite(query).all() or not np.isfinite(context).all():
        raise ValueError('Invalid retrieval alignment or vectors.')
    y = rows['ORIGINALITY'].to_numpy(dtype = float)
    np.testing.assert_allclose(y, [source[identifier]['ORIGINALITY'] for identifier in ids])
    out = create_run(args.results_root, 'v0_naive_emb_predictor', 'retrieval_audit')
    write_json(out / 'run_config.json', {**vars(args), 'source_provenance': provenance,
                                        'source_cache_sha256': file_digest(args.source_run / 'retrieved_embeddings.npz'),
                                        'source_folds_sha256': file_digest(args.source_run / 'folds.csv')})
    folds.to_csv(out / 'folds.csv', index = False)

    # Read the frozen dictionary without modifying it; random controls use this exact vector space.
    with sqlite3.connect((args.source_run / 'reference_database.sqlite').resolve().as_uri() + '?mode=ro', uri = True) as db:
        entries = db.execute('SELECT id, publication_date, primary_vector, attributes FROM entries ORDER BY id').fetchall()
    dictionary_ids = np.asarray([entry[0] for entry in entries])
    dictionary_dates = np.asarray([entry[1] for entry in entries])
    dictionary_vectors = np.stack([np.frombuffer(entry[2], dtype = '<f4') for entry in entries])
    attributes = [json.loads(entry[3]) for entry in entries]
    index_by_id = {identifier: index for index, identifier in enumerate(dictionary_ids)}
    title_index = {}
    for index, item in enumerate(attributes):
        title = re.sub(r'\W+', '', item['title'].casefold())
        if title:
            title_index.setdefault(title, []).append(index)
    for i in range(len(rows)):
        for j in np.flatnonzero(mask[i]):
            index = index_by_id[neighbour_ids[i, j]]
            np.testing.assert_array_equal(context[i, j], dictionary_vectors[index])
            assert dictionary_dates[index] < rows.iloc[i]['reference_date']
    log(f'Loaded {len(entries)} dictionary papers and {len(rows)} aligned submissions.')

    # Fetch parsed bibliographies at the same upstream revision as the local PeerRead download.
    acquisition = json.loads((args.peerread_raw / 'acquisition.json').read_text())
    commit = acquisition['commit']
    reference_root = args.reference_cache / commit
    reference_files, download_errors = {}, []
    with ThreadPoolExecutor(max_workers = args.download_workers) as executor:
        pending = {}
        for identifier in ids:
            row = source[identifier]
            relative = Path(row['source_path'].replace('/reviews/', '/parsed_pdfs/')).with_suffix('.pdf.json')
            destination = reference_root / relative
            reference_files[identifier] = destination
            if not destination.exists():
                url = f'https://raw.githubusercontent.com/allenai/PeerRead/{commit}/{relative.as_posix()}'
                pending[executor.submit(fetch, url)] = (identifier, destination)
        for number, future in enumerate(as_completed(pending), start = 1):
            identifier, destination = pending[future]
            try:
                payload = future.result()
                json.loads(payload)
                destination.parent.mkdir(parents = True, exist_ok = True)
                destination.write_bytes(payload)
            except HTTPError as error:
                if error.code != 404:
                    raise
                download_errors.append({'id': identifier, 'status': 'parsed_file_unavailable'})
            if number % 25 == 0:
                log(f'Cached {number}/{len(pending)} parsed manuscripts.')
    write_json(out / 'reference_sources.json', {'repository': 'allenai/PeerRead', 'commit': commit,
                                               'missing': download_errors,
                                               'files': {identifier: {'path': str(path), 'sha256': file_digest(path)}
                                                         for identifier, path in reference_files.items() if path.exists()}})

    # Exact normalised-title matches are conservative evidence, not proof that unmatched papers are absent.
    references, coverage = [], []
    for i, row in rows.iterrows():
        path = reference_files[row['id']]
        parsed = json.loads(path.read_text()) if path.exists() else {}
        bibliography = parsed.get('metadata', {}).get('references') or []
        seen, matched, eligible, retrieved = set(), 0, 0, 0
        retrieved_ids = set(neighbour_ids[i][mask[i]])
        for reference in bibliography:
            title = (reference.get('title') or '').strip()
            normalised = re.sub(r'\W+', '', title.casefold())
            if not normalised or normalised in seen:
                continue
            seen.add(normalised)
            matches = title_index.get(normalised, [])
            prior = [j for j in matches if dictionary_dates[j] < row['reference_date']]
            hits = [j for j in prior if dictionary_ids[j] in retrieved_ids]
            matched += bool(matches)
            eligible += bool(prior)
            retrieved += bool(hits)
            references.append({'id': row['id'], 'reference_title': title, 'reference_year': reference.get('year'),
                               'dictionary_ids': '|'.join(dictionary_ids[matches]), 'eligible_ids': '|'.join(dictionary_ids[prior]),
                               'retrieved_ids': '|'.join(dictionary_ids[hits]), 'ambiguous_title': len(matches) > 1})
        coverage.append({'id': row['id'], 'subset': row['subset'], 'parsed_available': path.exists(),
                         'parsed_reference_count': len(bibliography), 'unique_titled_references': len(seen),
                         'matched_in_dictionary': matched, 'matched_before_cutoff': eligible, 'retrieved_reference_count': retrieved,
                         'dictionary_title_match_rate': matched / len(seen) if seen else np.nan,
                         'retrieval_recall_of_eligible_matches': retrieved / eligible if eligible else np.nan,
                         'ORIGINALITY_count': source[row['id']]['ORIGINALITY_count'],
                         'ORIGINALITY_std': source[row['id']]['ORIGINALITY_std']})
    reference_table, coverage_table = pd.DataFrame(references), pd.DataFrame(coverage)
    reference_table.to_csv(out / 'reference_matches.csv', index = False)
    coverage_table.to_csv(out / 'reference_coverage.csv', index = False)
    fig, axes = plt.subplots(1, 2, figsize = (10, 4), layout = 'constrained')
    for ax, column, title in zip(axes, ['dictionary_title_match_rate', 'retrieval_recall_of_eligible_matches'],
                                ['Reference title matches in dictionary', 'Retrieval recall of eligible title matches']):
        for subset, group in coverage_table.groupby('subset'):
            ax.hist(group[column].dropna(), bins = np.linspace(0, 1, 11), alpha = 0.5, label = subset)
        ax.set(xlabel = title, ylabel = 'Manuscripts')
        ax.legend()
    fig.savefig(out / 'reference_coverage.png', dpi = 180)
    plt.close(fig)
    log('Reference coverage measured; preparing the qualitative inspection pack.')

    # Select score extremes within each venue; this is an exploratory audit, not a representative estimate.
    selected = []
    for subset, group in rows.groupby('subset'):
        ordered = group.sort_values(['ORIGINALITY', 'id'])
        selected.extend((int(i), 'low') for i in ordered.head(args.audit_per_extreme).index)
        selected.extend((int(i), 'high') for i in ordered.tail(args.audit_per_extreme).index if i not in ordered.head(args.audit_per_extreme).index)
    corpus_path = Path(provenance['corpus'])
    if not corpus_path.is_absolute():
        corpus_path = Path.cwd() / corpus_path
    if file_digest(corpus_path) != provenance['corpus_sha256']:
        raise ValueError('Corpus text differs from the source run.')
    needed = {neighbour_ids[i, j] for i, _ in selected for j in np.flatnonzero(mask[i])}
    abstracts, health = {}, []
    dictionary_set = set(dictionary_ids)
    # Flag possible proceedings volumes for inspection; a title heuristic is not a document-type verdict.
    for chunk in pd.read_csv(corpus_path, usecols = ['openalex_id', 'title', 'abstract', 'doc_type'], keep_default_na = False, chunksize = 1000):
        abstracts.update(chunk[chunk['openalex_id'].isin(needed)].set_index('openalex_id')['abstract'].to_dict())
        for record in chunk[chunk['openalex_id'].isin(dictionary_set)].to_dict('records'):
            title = record['title'].strip()
            suspect = bool(re.search(r'^(?:proceedings\b|.*?conference of the (?:european|north american) chapter of the association)', title, flags = re.IGNORECASE))
            health.append({'id': record['openalex_id'], 'title': title, 'doc_type': record['doc_type'],
                           'missing_abstract': not record['abstract'].strip(), 'possible_proceedings_volume': suspect})
    health = pd.DataFrame(health).set_index('id').loc[dictionary_ids].reset_index()
    health.to_csv(out / 'dictionary_health.csv', index = False)
    retrieval_health = []
    health_index = health.set_index('id')
    for i, row in rows.iterrows():
        papers = health_index.loc[neighbour_ids[i][mask[i]]]
        retrieval_health.append({'id': row['id'], 'neighbours': len(papers),
                                 'missing_abstract': int(papers['missing_abstract'].sum()),
                                 'possible_proceedings_volume': int(papers['possible_proceedings_volume'].sum())})
    pd.DataFrame(retrieval_health).to_csv(out / 'retrieval_health.csv', index = False)
    page = ['<!doctype html><meta charset="utf-8"><title>Retrieval audit</title>',
            '<style>body{max-width:1050px;margin:2em auto;font:16px/1.5 sans-serif}article{border-top:2px solid #444;padding:1em 0}details{margin:1em 0}small{color:#555}</style>',
            '<h1>Retrieval audit</h1><p>Five low and five high ORIGINALITY manuscripts per venue. Inspect topic overlap, shared problem/method and relevance as prior work separately. Citation matches are only a proxy. No relevance judgement has been assigned automatically.</p>']
    review_rows = []
    for i, band in selected:
        row, manuscript = rows.iloc[i], source[rows.iloc[i]['id']]
        page.append(f'<article><h2>{html.escape(manuscript["title"])}</h2><p>{html.escape(row["id"])} | {band} score group | ORIGINALITY {row["ORIGINALITY"]} | cutoff {row["reference_date"]}</p><p>{html.escape(manuscript["abstract"])}</p>')
        for rank, j in enumerate(sorted(np.flatnonzero(mask[i]), key = lambda j: -cosine[i, j]), start = 1):
            identifier = neighbour_ids[i, j]
            index = index_by_id[identifier]
            title = attributes[index]['title']
            matched_reference = any(identifier in value.split('|') for value in reference_table.loc[reference_table['id'] == row['id'], 'retrieved_ids'])
            page.append(f'<details><summary>{rank}. {html.escape(title)}</summary><p>{dictionary_dates[index]} | cosine {cosine[i, j]:.3f} | exact reference-title match: {matched_reference}</p><p>{html.escape(abstracts.get(identifier, "Abstract unavailable."))}</p></details>')
            review_rows.append({'id': row['id'], 'score_band': band, 'ORIGINALITY': row['ORIGINALITY'], 'query_title': manuscript['title'],
                                'neighbour_id': identifier, 'rank': rank, 'neighbour_title': title, 'reference_title_match': matched_reference,
                                'same_topic': '', 'same_problem_or_method': '', 'relevant_precedent': '', 'notes': ''})
        page.append('</article>')
    (out / 'inspection.html').write_text('\n'.join(page), encoding = 'utf-8')
    pd.DataFrame(review_rows).to_csv(out / 'manual_relevance.csv', index = False)

    # Draw uniform date-eligible controls without replacement, matching each query's neighbour count.
    # Natural overlap with retrieved neighbours is allowed; excluding them would bias the null control.
    random_indices = np.full((args.random_draws, len(rows), mask.shape[1]), -1, dtype = int)
    random_means = np.zeros((args.random_draws, *query.shape), dtype = np.float32)
    counts = mask.sum(axis = 1)
    for draw in range(args.random_draws):
        rng = np.random.default_rng(args.seed + draw)
        for i, row in rows.iterrows():
            eligible = np.flatnonzero((dictionary_dates < row['reference_date']) & (dictionary_ids != row['id']))
            chosen = rng.choice(eligible, size = int(counts[i]), replace = False)
            random_indices[draw, i, :len(chosen)] = chosen
            if len(chosen):
                random_means[draw, i] = dictionary_vectors[chosen].mean(axis = 0)
    random_ids = np.full(random_indices.shape, '', dtype = dictionary_ids.dtype)
    random_ids[random_indices >= 0] = dictionary_ids[random_indices[random_indices >= 0]]
    np.savez_compressed(out / 'random_context.npz', id = ids, neighbour_id = random_ids, mean_embedding = random_means)
    retrieved_mean = (context * mask[:, :, None]).sum(axis = 1) / np.maximum(counts[:, None], 1)

    # Use one training-query-only PCA for every arm: even the query-only control is independent of context.
    # [query, query - mean(context)] avoids adding an exactly redundant third block for mean(context).
    predictions = []
    for repeat in sorted(folds['repeat'].unique()):
        assignment = folds[folds['repeat'] == repeat].set_index('id').loc[ids, 'fold'].to_numpy()
        for fold in sorted(np.unique(assignment)):
            train, test = np.flatnonzero(assignment != fold), np.flatnonzero(assignment == fold)
            assert not set(rows.iloc[train]['group']) & set(rows.iloc[test]['group'])
            pca = PCA(n_components = min(args.components, len(train) - 1, query.shape[1]), svd_solver = 'full').fit(query[train])
            projected_query = pca.transform(query)
            mean, scale = y[train].mean(), y[train].std()
            scale = scale if scale > 0 else 1.0
            target = (y[train] - mean) / scale
            checkpoint = out / f'repeat_{repeat}_fold_{fold}'
            checkpoint.mkdir()
            np.savez_compressed(checkpoint / 'projection.npz', mean = pca.mean_, components = pca.components_, train = train, test = test)
            arms = [('query_ridge', -1, None), ('retrieved_difference', -1, retrieved_mean)]
            arms.extend(('random_difference', draw, random_means[draw]) for draw in range(args.random_draws))
            for method, draw, means in arms:
                features = projected_query
                if means is not None:
                    difference = (query - means) @ pca.components_.T
                    difference[counts == 0] = 0
                    features = np.concatenate([projected_query, difference, (counts > 0)[:, None]], axis = 1)
                scaler = StandardScaler().fit(features[train])
                model = Ridge(alpha = args.ridge_alpha).fit(scaler.transform(features[train]), target)
                values = model.predict(scaler.transform(features[test])) * scale + mean
                if not np.isfinite(values).all():
                    raise ValueError('Non-finite regression predictions.')
                np.savez_compressed(checkpoint / f'{method}_{draw}.npz', feature_mean = scaler.mean_, feature_scale = scaler.scale_,
                                    coef = model.coef_, intercept = model.intercept_, target_mean = mean, target_scale = scale)
                predictions.extend({'id': ids[i], 'subset': rows.iloc[i]['subset'], 'repeat': int(repeat), 'fold': int(fold),
                                    'method': method, 'draw': draw, 'ORIGINALITY': y[i], 'prediction': value}
                                   for i, value in zip(test, values))
            for method, value in [('training_mean', mean), ('training_median', np.median(y[train]))]:
                predictions.extend({'id': ids[i], 'subset': rows.iloc[i]['subset'], 'repeat': int(repeat), 'fold': int(fold),
                                    'method': method, 'draw': -1, 'ORIGINALITY': y[i], 'prediction': value} for i in test)
            log(f'Audit repeat {repeat + 1}, fold {fold + 1}: retrieved context and {args.random_draws} random controls evaluated.')
    predictions = pd.DataFrame(predictions)
    predictions.to_csv(out / 'predictions.csv', index = False)
    scores = []
    for (repeat, method, draw), group in predictions.groupby(['repeat', 'method', 'draw']):
        for name, part in [('all', group), *list(group.groupby('subset'))]:
            scores.append({'repeat': repeat, 'method': method, 'draw': draw, 'group': name,
                           **metrics(part['ORIGINALITY'].to_numpy(), part['prediction'].to_numpy(), regression = True)})
    scores = pd.DataFrame(scores)
    scores.to_csv(out / 'metrics.csv', index = False)
    aggregate = scores.groupby(['group', 'method'])[['mae', 'rmse', 'spearman']].agg(['mean', 'std'])
    aggregate.to_csv(out / 'metrics_summary.csv')
    # Pair errors by manuscript and repeat; random draws are controls, not independent datasets.
    retrieved = predictions[predictions['method'] == 'retrieved_difference'][['id', 'repeat', 'prediction']].rename(columns = {'prediction': 'retrieved_prediction'})
    paired = predictions[predictions['method'].isin(['random_difference', 'query_ridge'])].merge(retrieved, on = ['id', 'repeat'], validate = 'many_to_one')
    paired['retrieved_minus_control_absolute_error'] = abs(paired['retrieved_prediction'] - paired['ORIGINALITY']) - abs(paired['prediction'] - paired['ORIGINALITY'])
    paired.to_csv(out / 'paired_errors.csv', index = False)
    fig, axes = plt.subplots(1, 3, figsize = (14, 4), layout = 'constrained')
    methods = ['training_mean', 'training_median', 'query_ridge', 'retrieved_difference', 'random_difference']
    overall = scores[scores['group'] == 'all']
    for ax, metric in zip(axes, ['mae', 'rmse', 'spearman']):
        for index, method in enumerate(methods):
            values = overall.loc[overall['method'] == method, metric]
            ax.scatter(np.full(len(values), index), values, alpha = 0.5)
        ax.set_xticks(range(len(methods)), methods, rotation = 35, ha = 'right')
        ax.set_ylabel(metric.upper() if metric != 'spearman' else 'Spearman')
    fig.savefig(out / 'context_controls.png', dpi = 180)
    plt.close(fig)
    totals = coverage_table[['unique_titled_references', 'matched_in_dictionary', 'matched_before_cutoff', 'retrieved_reference_count']].sum().to_dict()
    note = ('Exact normalised-title matching underestimates coverage when references are malformed or titles differ. '
            'All titled references form the coverage denominator, including references outside the date/venue scope. '
            'Retrieval recall uses only references matched to dictionary papers before the query cutoff. '
            'Citations are an imperfect relevance proxy; manual relevance cells are intentionally unfilled. '
            'Score extremes are selected for qualitative inspection, not representative performance estimation. '
            'Random contexts match counts and cutoff dates, but not age or venue distributions. '
            'All arms use training-query-only PCA, fixed alpha and the same grouped folds. Query plus difference is algebraically sufficient to represent query plus mean context. '
            'Random-draw and repeat variation are not independent confidence intervals. Cohorts have already been inspected; this is exploratory.\n')
    (out / 'summary.txt').write_text(aggregate.to_string() + '\n\nReference totals: ' + json.dumps(totals) + '\n\n' + note)
    write_json(out / 'COMPLETE.json', {'records': len(rows), 'dictionary_records': len(entries), 'inspection_manuscripts': len(selected),
                                     'reference_totals': totals, 'parsed_manuscripts': int(coverage_table['parsed_available'].sum()),
                                     'missing_dictionary_abstracts': int(health['missing_abstract'].sum()),
                                     'possible_proceedings_volumes': int(health['possible_proceedings_volume'].sum())})
    (out / 'INCOMPLETE').unlink()
    log(overall.groupby('method')[['mae', 'rmse', 'spearman']].mean().to_string())
    log(f'Retrieval audit complete: {out}', 'OK')

# file: scoring_comparison.py
# Compare three novelty rules on exactly the same cached neighbours
# run with `python -m models.novelty_nlp.models.v0_naive_predictor.experiments.scoring_comparison`

from __future__ import annotations

# [SETUP] ====================================
SOURCE_RUN = './results/novelty_nlp/v0_naive_predictor/run_20261201T222555Z_f72889fc'
SUBMISSIONS = './data/novelty_nlp/peerread/submissions.csv'
RESULTS_ROOT = './results'
DECAY_PER_YEAR = 0.1
FOLDS = 5
REPEATS = 3
SEED = 433
# ============================================

# import libraries
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from models.novelty_nlp.modules.evaluation import load_queries, make_folds, metrics
from models.novelty_nlp.modules.runtime import create_run, write_json
from models.novelty_nlp.models.v0_naive_predictor.network import NoveltyPredictor
from utility.logging import log
from utility.packer import file_digest


# [Main] No fitting, encoding or retrieval; only the aggregation rule changes
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Compare cached-neighbour novelty scoring methods.')
    for name, value in [('source_run', SOURCE_RUN), ('submissions', SUBMISSIONS), ('results_root', RESULTS_ROOT)]:
        parser.add_argument('--' + name.replace('_', '-'), type = Path, default = Path(value))
    for name, value in [('decay_per_year', DECAY_PER_YEAR), ('folds', FOLDS), ('repeats', REPEATS), ('seed', SEED)]:
        parser.add_argument('--' + name.replace('_', '-'), type = type(value), default = value)
    args = parser.parse_args()
    _, rows = load_queries(args.source_run, args.submissions)
    config = json.loads((args.source_run / 'run_config.json').read_text())
    evidence = {}
    for line in (args.source_run / 'neighbours.jsonl').read_text().splitlines():
        item = json.loads(line)
        if item['id'] in evidence:
            raise ValueError('Duplicate cached query ID.')
        evidence[item['id']] = item
    out = create_run(args.results_root, 'v0_naive_predictor', 'scoring_comparison')
    write_json(out / 'run_config.json', {**vars(args), 'source_config': config,
                                        'neighbours_sha256': file_digest(args.source_run / 'neighbours.jsonl'),
                                        'note': 'Same cached top-k for every method. No fitting; folds align with the NN comparison.'})
    folds = make_folds(rows, args.folds, args.repeats, args.seed)
    folds.to_csv(out / 'folds.csv', index = False)
    results = []
    for method in ('time_decay_sum', 'similarity_sum', 'max_similarity'):
        predictor = NoveltyPredictor(None, config['top_k'], args.decay_per_year, method)
        for row in rows.to_dict('records'):
            item = evidence[row['id']]
            prediction, _ = predictor.score_neighbours({'id': row['id'], 'reference_date': item['reference_date']}, item['neighbours'])
            results.append({**prediction, 'method': method, 'subset': row['subset'], 'ORIGINALITY': row['ORIGINALITY']})
    table = pd.DataFrame(results)
    table.to_csv(out / 'predictions.csv', index = False)
    usable = table[table['status'] == 'ok']
    summaries = []
    for method, group in usable.groupby('method'):
        for name, part in [('all', group), *list(group.groupby('subset'))]:
            summaries.append({'method': method, 'group': name,
                              **metrics(part['ORIGINALITY'].to_numpy(), part['novelty_score'].to_numpy())})
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / 'metrics.csv', index = False)
    # Fold-level correlations show sensitivity on the same partitions as the supervised baseline.
    partitioned = usable.merge(folds, on = 'id', validate = 'many_to_many')
    fold_metrics = []
    for (method, repeat, fold), part in partitioned.groupby(['method', 'repeat', 'fold']):
        fold_metrics.append({'method': method, 'repeat': int(repeat), 'fold': int(fold),
                             **metrics(part['ORIGINALITY'].to_numpy(), part['novelty_score'].to_numpy())})
    pd.DataFrame(fold_metrics).to_csv(out / 'fold_metrics.csv', index = False)
    fig, axes = plt.subplots(1, 3, figsize = (12, 4), layout = 'constrained')
    for ax, (method, part) in zip(axes, usable.groupby('method')):
        for venue, group in part.groupby('subset'):
            ax.scatter(group['novelty_score'], group['ORIGINALITY'], s = 15, alpha = 0.65, label = venue)
        ax.set(xlabel = 'Novelty index', ylabel = 'ORIGINALITY', title = method)
        ax.ticklabel_format(axis = 'x', style = 'sci', scilimits = (-3, 3))
        ax.legend()
    fig.savefig(out / 'scoring_comparison.png', dpi = 180)
    plt.close(fig)
    (out / 'summary.txt').write_text(summary.to_string(index = False) + '\n\nThese are uncalibrated indices, so reviewer-scale MAE/RMSE are not reported. No-prior-art rows are excluded from correlation. Repeated partitions do not create additional independent observations. Approximate venue-year dates and possible undetected query versions remain limitations.\n')
    write_json(out / 'COMPLETE.json', {'records': len(rows), 'methods': 3})
    (out / 'INCOMPLETE').unlink()
    log(summary.to_string(index = False))
    log(f'Scoring comparison complete: {out}', 'OK')

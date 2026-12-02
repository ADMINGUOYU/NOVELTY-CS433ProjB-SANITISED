# file: pipeline.py
# Build the dictionary, retrieve embeddings and evaluate ridge and GRU in one local run
# run with `python -m models.novelty_nlp.models.v0_naive_emb_predictor.pipeline`

from __future__ import annotations

# [SETUP] ====================================
# Inputs and outputs; no preceding variant run is required
CORPUS = './data/novelty_nlp/openalex_dataset/works.csv'
SUBMISSIONS = './data/novelty_nlp/peerread/submissions.csv'
ENCODER_ASSETS = './data/novelty_nlp/openalex_tagger_v3'
RESULTS_ROOT = './results'

# Dictionary, chronology and encoder metadata
TOP_K = 10
DATE_POLICY = 'venue_year_start'
DOC_TYPE = 'Journal'
BATCH_SIZE = 16
CHUNK_SIZE = 256

# Matched manuscript folds and shared training-only projection
FOLDS = 5
REPEATS = 3
SEED = 433
COMPONENTS = 32
RIDGE_ALPHA = 100.0

# Small sequence regressor; fixed settings, no outer-test tuning
HIDDEN = 16
DROPOUT = 0.2
EPOCHS = 150
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.01
DEVICE = 'cuda'
# ============================================

# import libraries
import argparse
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from models.novelty_nlp.modules.evaluation import make_folds, metrics
from models.novelty_nlp.modules.runtime import create_run, write_json
from models.novelty_nlp.models.v0_naive_emb_predictor.build_dictionary import build
from models.novelty_nlp.models.v0_naive_emb_predictor.network import SequenceRegressor
from utility.logging import log


# [Function] Always run dictionary preparation and both downstream approaches
def run(args: argparse.Namespace, encoder = None, encoder_provenance: dict | None = None, experiment: str | None = None, recurrent: str = 'gru') -> Path:
    if recurrent not in ('gru', 'lstm'):
        raise ValueError('The recurrent network must be gru or lstm.')
    if min(args.components, args.hidden, args.epochs, args.repeats) < 1 or args.folds < 2 or not 0 <= args.dropout < 1:
        raise ValueError('Invalid fold, architecture or training settings.')
    if not all(np.isfinite(value) and value > 0 for value in (args.ridge_alpha, args.learning_rate, args.weight_decay)):
        raise ValueError('Regularisation and learning rate must be finite and positive.')
    if not 1 <= args.top_k <= 10000 or min(args.batch_size, args.chunk_size) < 1:
        raise ValueError('Invalid retrieval or batch configuration.')
    if args.seed < 0:
        raise ValueError('Seed must be non-negative.')
    started = time.monotonic()
    out = create_run(args.results_root, 'v0_naive_emb_predictor', experiment)
    write_json(out / 'run_config.json', {**vars(args), 'torch_version': str(torch.__version__),
                                        'encoder': encoder_provenance or {'name': 'OpenAlex tagger V3'},
                                        'recurrent': recurrent,
                                        'architecture': f'Shared PCA; ridge over flattened chronological neighbours plus query, {recurrent.upper()} over neighbours then query.',
                                        'protocol': 'Repeated manuscript-grouped venue-stratified CV; training-only PCA/scaling; fixed hyperparameters and epochs.',
                                        'time_features': 'Chronological ordering only. No explicit age or query-year input.',
                                        'date_note': 'Venue-year start is an approximate cutoff, not a known submission date.'})
    query, neighbours, mask, rows = build(args, out, encoder = encoder, encoder_provenance = encoder_provenance)
    y = rows['ORIGINALITY'].to_numpy(dtype = float)
    assignments = make_folds(rows, args.folds, args.repeats, args.seed)
    assignments.to_csv(out / 'folds.csv', index = False)
    predictions, losses = [], []
    for repeat in range(args.repeats):
        folds = assignments[assignments['repeat'] == repeat].set_index('id').loc[rows['id'], 'fold'].to_numpy()
        for fold in range(args.folds):
            train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
            # Fit one semantic coordinate system using only training queries and their retrieved context.
            # Repeated dictionary vectors count once; held-out-only tokens and padding are excluded.
            tokens = np.unique(np.concatenate([query[train], neighbours[train][mask[train]]]), axis = 0)
            dimension = min(args.components, len(tokens) - 1, tokens.shape[1])
            if dimension < 1:
                raise ValueError('Insufficient training token variation for PCA.')
            pca = PCA(n_components = dimension, svd_solver = 'randomized', random_state = args.seed + repeat * args.folds + fold)
            scaler = StandardScaler()
            scaler.fit(pca.fit_transform(tokens))
            projected_query = scaler.transform(pca.transform(query)).astype(np.float32)
            projected_context = np.zeros((*mask.shape, dimension), dtype = np.float32)
            if mask.any():
                projected_context[mask] = scaler.transform(pca.transform(neighbours[mask])).astype(np.float32)
            # Ridge receives individual neighbour coordinates, not cosine summaries or averaged context.
            # The query has a fixed final position; masks distinguish absent neighbours from zero coordinates.
            features = np.concatenate([projected_context.reshape(len(rows), -1), projected_query, mask.astype(np.float32)], axis = 1)
            target_mean, target_scale = float(y[train].mean()), float(y[train].std())
            target_scale = target_scale if target_scale > 0 else 1.0
            target = ((y[train] - target_mean) / target_scale).astype(np.float32)
            ridge = Ridge(alpha = args.ridge_alpha).fit(features[train], target)
            query_ridge = Ridge(alpha = args.ridge_alpha).fit(projected_query[train], target)

            # The recurrent network sees the same reduced embeddings, ending with the query; no ratings enter inputs.
            torch.manual_seed(args.seed + repeat * args.folds + fold)
            model = SequenceRegressor(dimension, args.hidden, args.dropout, recurrent = recurrent).to(args.device)
            optimiser = torch.optim.AdamW(model.parameters(), lr = args.learning_rate, weight_decay = args.weight_decay)
            training_context = torch.from_numpy(projected_context[train]).to(args.device)
            training_query = torch.from_numpy(projected_query[train]).to(args.device)
            training_mask = torch.from_numpy(mask[train]).to(args.device)
            labels = torch.from_numpy(target).to(args.device)
            model.train()
            for epoch in range(args.epochs):
                optimiser.zero_grad()
                loss = torch.nn.functional.mse_loss(model(training_context, training_query, training_mask), labels)
                if not torch.isfinite(loss):
                    raise ValueError('Non-finite training loss.')
                loss.backward()
                optimiser.step()
                losses.append({'repeat': repeat, 'fold': fold, 'epoch': epoch + 1,
                               'training_mse_standardised': float(loss.detach().cpu())})
            model.eval()
            with torch.no_grad():
                neural = model(torch.from_numpy(projected_context[test]).to(args.device),
                               torch.from_numpy(projected_query[test]).to(args.device),
                               torch.from_numpy(mask[test]).to(args.device)).cpu().numpy() * target_scale + target_mean
            estimates = {'training_mean': np.full(len(test), target_mean),
                         'query_ridge': query_ridge.predict(projected_query[test]) * target_scale + target_mean,
                         'context_ridge': ridge.predict(features[test]) * target_scale + target_mean,
                         f'context_{recurrent}': neural}
            for method, values in estimates.items():
                if not np.isfinite(values).all():
                    raise ValueError(f'Non-finite predictions from {method}.')
                for index, value in zip(test, values):
                    predictions.append({'id': rows.iloc[index]['id'], 'subset': rows.iloc[index]['subset'],
                                        'repeat': repeat, 'fold': fold, 'method': method, 'ORIGINALITY': y[index],
                                        'prediction': float(value), 'prior_count': int(mask[index].sum())})
            # Save enough numeric state to reproduce every fold's held-out predictions.
            checkpoint = out / f'repeat_{repeat}_fold_{fold}'
            checkpoint.mkdir()
            np.savez_compressed(checkpoint / 'preprocessing.npz', pca_mean = pca.mean_, pca_components = pca.components_,
                                feature_mean = scaler.mean_, feature_scale = scaler.scale_,
                                target_mean = target_mean, target_scale = target_scale,
                                ridge_coef = ridge.coef_, ridge_intercept = ridge.intercept_,
                                query_ridge_coef = query_ridge.coef_, query_ridge_intercept = query_ridge.intercept_,
                                train_indices = train, test_indices = test)
            torch.save({name: value.detach().cpu() for name, value in model.state_dict().items()}, checkpoint / f'{recurrent}.pt')
            write_json(checkpoint / 'model_config.json', {'dimension': dimension, 'hidden': args.hidden, 'dropout': args.dropout,
                                                         'recurrent': recurrent, 'top_k': args.top_k, 'training_unique_tokens': len(tokens)})
            log(f'Repeat {repeat + 1}/{args.repeats}, fold {fold + 1}/{args.folds}: ridge and {recurrent.upper()} evaluated on {len(test)} held-out papers.')
    table = pd.DataFrame(predictions)
    table.to_csv(out / 'predictions.csv', index = False)
    pd.DataFrame(losses).to_csv(out / 'training_losses.csv', index = False)
    records = []
    for (repeat, method), group in table.groupby(['repeat', 'method']):
        for name, part in [('all', group), *list(group.groupby('subset'))]:
            records.append({'repeat': int(repeat), 'method': method, 'group': name,
                            **metrics(part['ORIGINALITY'].to_numpy(), part['prediction'].to_numpy(), regression = True)})
    summary = pd.DataFrame(records)
    summary.to_csv(out / 'metrics.csv', index = False)
    aggregate = summary.groupby(['group', 'method'])[['mae', 'rmse', 'pearson', 'spearman']].agg(['mean', 'std'])
    aggregate.to_csv(out / 'metrics_across_repeats.csv')
    # Pair each model's errors with the mean baseline on identical held-out manuscripts.
    paired = table.pivot(index = ['repeat', 'id', 'ORIGINALITY'], columns = 'method', values = 'prediction').reset_index()
    for method in ('query_ridge', 'context_ridge', f'context_{recurrent}'):
        paired[method + '_absolute_error_difference'] = (paired[method] - paired['ORIGINALITY']).abs() - (paired['training_mean'] - paired['ORIGINALITY']).abs()
    paired.to_csv(out / 'paired_predictions.csv', index = False)
    fig, axes = plt.subplots(1, 2, figsize = (10, 4), layout = 'constrained')
    overall = summary[summary['group'] == 'all']
    names = ('training_mean', 'query_ridge', 'context_ridge', f'context_{recurrent}')
    for ax, metric in zip(axes, ('mae', 'spearman')):
        for index, method in enumerate(names):
            values = overall[overall['method'] == method][metric]
            ax.scatter(np.full(len(values), index), values)
        ax.set_xticks(range(len(names)), ['Mean', 'Query ridge', 'Context ridge', f'Context {recurrent.upper()}'], rotation = 20)
        ax.set(ylabel = metric.upper() if metric == 'mae' else 'Spearman correlation', title = 'Out-of-fold predictions')
    fig.savefig(out / 'comparison.png', dpi = 180)
    plt.close(fig)
    interpretation = ('Repeated splits describe partition/initialisation sensitivity, not independent confidence intervals. '
                      'ORIGINALITY is the experimental novelty proxy. Dates are approximate and query years are confounded with venue. '
                      'There are no explicit age features; ordering alone does not establish a temporal benefit. '
                      'PCA/scaling use training queries and their retrieved embeddings only. The query-ridge control shares this projection. '
                      'The frozen encoder may have seen overlapping historical papers; title exclusion does not detect every version. '
                      'No settings were selected using outer-test scores. No all-data final model was trained.\n')
    (out / 'summary.txt').write_text(aggregate.to_string() + '\n\n' + interpretation)
    write_json(out / 'COMPLETE.json', {'records': len(rows), 'folds': args.folds, 'repeats': args.repeats,
                                     'elapsed_seconds': time.monotonic() - started})
    (out / 'INCOMPLETE').unlink()
    log(overall.groupby('method')[['mae', 'rmse', 'spearman']].mean().to_string())
    log(f'Embedding-context pipeline complete: {out}', 'OK')
    return out


# [Main] One launch always builds the dictionary and evaluates both ridge and NN
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Build retrieved embedding sequences and evaluate ridge and a small GRU.')
    for name, value in [('corpus', CORPUS), ('submissions', SUBMISSIONS), ('encoder_assets', ENCODER_ASSETS), ('results_root', RESULTS_ROOT)]:
        parser.add_argument('--' + name.replace('_', '-'), type = Path, default = Path(value))
    for name, value in [('top_k', TOP_K), ('date_policy', DATE_POLICY), ('doc_type', DOC_TYPE), ('batch_size', BATCH_SIZE), ('chunk_size', CHUNK_SIZE),
                         ('folds', FOLDS), ('repeats', REPEATS), ('seed', SEED), ('components', COMPONENTS), ('ridge_alpha', RIDGE_ALPHA),
                         ('hidden', HIDDEN), ('dropout', DROPOUT), ('epochs', EPOCHS), ('learning_rate', LEARNING_RATE),
                         ('weight_decay', WEIGHT_DECAY), ('device', DEVICE)]:
        parser.add_argument('--' + name.replace('_', '-'), type = type(value), default = value)
    run(parser.parse_args())

# file: temporal_transformer.py
# Evaluate switchable temporal features on identical retrieved paper sequences and folds
# run with `python -m models.novelty_nlp.models.v0_naive_emb_predictor.experiments.temporal_transformer`

from __future__ import annotations

# [SETUP] ====================================
# Previous pipeline output and matching source labels; choose a completed cleaned-dictionary run
SOURCE_RUN = './results/novelty_nlp/v0_naive_emb_predictor/experiments/specter2/<your run>'
SUBMISSIONS = './data/novelty_nlp/peerread/submissions.csv'
RESULTS_ROOT = './results'

# Shared semantic projection and compact Transformer
COMPONENTS = 32
WIDTH = 32
HEADS = 2
LAYERS = 1
DROPOUT = 0.2

# Fixed time units; do not normalise separately within each sequence
TIME_ORIGIN = '2000-01-01'
DAYS_PER_YEAR = 365.25
ABSOLUTE_SCALE = 10.0
FREQUENCIES = 4
MIN_PERIOD = 1.0
MAX_PERIOD = 64.0
LEARN_FREQUENCIES = 1

# Fixed training schedule and reproducible within-manuscript timestamp shuffles
SEED = 433
EPOCHS = 150
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.01
DEVICE = 'cuda'

# Each arm uses the same modules; disabled branches contribute zeros at fusion.
# Shuffling applies to neighbour dates before deriving absolute dates and relative ages.
CONFIGURATIONS = {
    'semantic_only': dict(semantics = True, relative = False, absolute = False, shuffle = False),
    'relative_time': dict(semantics = True, relative = True, absolute = False, shuffle = False),
    'absolute_time': dict(semantics = True, relative = False, absolute = True, shuffle = False),
    'combined_time': dict(semantics = True, relative = True, absolute = True, shuffle = False),
    'relative_shuffled': dict(semantics = True, relative = True, absolute = False, shuffle = True),
    'absolute_shuffled': dict(semantics = True, relative = False, absolute = True, shuffle = True),
    'combined_shuffled': dict(semantics = True, relative = True, absolute = True, shuffle = True),
    'time_only': dict(semantics = False, relative = True, absolute = True, shuffle = False),
}
# ============================================

# import libraries
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from models.novelty_nlp.models.v0_naive_emb_predictor.network import TemporalTransformerRegressor
from models.novelty_nlp.modules.evaluation import metrics
from models.novelty_nlp.modules.runtime import create_run, write_json
from utility.logging import log
from utility.packer import file_digest


# [Function] One shared data, training and evaluation loop for all module configurations
def run(args: argparse.Namespace) -> Path:
    if min(args.components, args.width, args.heads, args.layers, args.frequencies, args.epochs) < 1 or args.width % args.heads:
        raise ValueError('Invalid projection, attention or epoch settings.')
    if args.seed < 0 or not 0 <= args.dropout < 1 or args.learn_frequencies not in (0, 1):
        raise ValueError('Invalid seed, dropout or frequency-learning setting.')
    positive = (args.min_period, args.max_period, args.absolute_scale, args.days_per_year, args.learning_rate, args.weight_decay)
    if not all(np.isfinite(value) and value > 0 for value in positive) or args.min_period > args.max_period:
        raise ValueError('Time scales and training parameters must be finite and positive.')
    if not (args.source_run / 'COMPLETE.json').is_file():
        raise ValueError('Set SOURCE_RUN to a completed embedding-context pipeline run.')
    provenance = json.loads((args.source_run / 'input_provenance.json').read_text())
    if provenance['submissions_sha256'] != file_digest(args.submissions):
        raise ValueError('Source manuscript data differs from the pipeline run.')
    rows = pd.read_csv(args.source_run / 'manuscripts.csv', keep_default_na = False)
    labels = pd.read_csv(args.submissions).set_index('id')
    assignments = pd.read_csv(args.source_run / 'folds.csv')
    with np.load(args.source_run / 'retrieved_embeddings.npz', allow_pickle = False) as cache:
        ids, query, neighbours, mask = cache['id'], cache['query'], cache['neighbours'], cache['mask']
        publication_dates, neighbour_ids = cache['publication_date'], cache['neighbour_id']
        y = cache['ORIGINALITY'].astype(float)
    if not rows['id'].is_unique or not np.array_equal(ids, rows['id']):
        raise ValueError('Manuscript IDs are duplicated or misaligned.')
    np.testing.assert_allclose(y, rows['ORIGINALITY'].astype(float))
    np.testing.assert_allclose(y, labels.loc[ids, 'ORIGINALITY'])
    if mask.dtype != bool or neighbours.shape != (*mask.shape, query.shape[1]) or len(query) != len(rows):
        raise ValueError('Invalid cached embedding shapes or mask.')
    if not np.isfinite(query).all() or not np.isfinite(neighbours).all() or not np.isfinite(y).all():
        raise ValueError('Non-finite source inputs.')
    if assignments.duplicated(['repeat', 'id']).any():
        raise ValueError('Duplicate fold assignments.')
    for _, group in assignments.groupby('repeat'):
        if set(group['id']) != set(ids) or group['fold'].nunique() < 2:
            raise ValueError('Incomplete source folds.')
    if assignments.empty:
        raise ValueError('No source folds.')

    # Parse real calendar dates explicitly. Query cutoffs retain their documented approximation.
    origin = np.datetime64(pd.to_datetime(args.time_origin, format = '%Y-%m-%d', errors = 'raise').date(), 'D')
    cutoffs = pd.to_datetime(rows['reference_date'], format = '%Y-%m-%d', errors = 'raise').to_numpy(dtype = 'datetime64[D]')
    dates = np.broadcast_to(cutoffs[:, None], mask.shape).copy()
    dates[mask] = pd.to_datetime(publication_dates[mask], format = '%Y-%m-%d', errors = 'raise').to_numpy(dtype = 'datetime64[D]')
    if np.isnat(cutoffs).any() or np.isnat(dates).any() or np.any(dates[mask] >= np.broadcast_to(cutoffs[:, None], mask.shape)[mask]):
        raise ValueError('Invalid dates or non-prior retrieved papers.')
    times = (np.concatenate([dates, cutoffs[:, None]], axis = 1) - origin).astype(float) / args.days_per_year
    valid = np.concatenate([mask, np.ones((len(rows), 1), dtype = bool)], axis = 1)
    shuffled = times.copy()
    permutation = np.tile(np.arange(mask.shape[1]), (len(rows), 1))
    rng = np.random.default_rng(args.seed)
    for i in range(len(rows)):
        positions = np.flatnonzero(mask[i])
        permutation[i, positions] = rng.permutation(positions)
        shuffled[i, positions] = times[i, permutation[i, positions]]
    # One fixed permutation per manuscript is shared by all shuffled arms, including held-out rows.
    # It is label-independent, preserves the age multiset and keeps the query date unchanged.
    started = time.monotonic()
    out = create_run(args.results_root, 'v0_naive_emb_predictor', 'temporal_transformer')
    write_json(out / 'run_config.json', {**vars(args), 'configurations': CONFIGURATIONS,
                                        'source_provenance': provenance, 'torch_version': str(torch.__version__),
                                        'source_hashes': {name: file_digest(args.source_run / name) for name in
                                                          ('retrieved_embeddings.npz', 'manuscripts.csv', 'folds.csv')},
                                        'projection': 'PCA and scaling fitted on training query embeddings only; shared across arms.',
                                        'time_note': 'Publication dates are stored metadata; venue-year start query cutoffs are approximate.',
                                        'attention_mask': 'All date-eligible papers at query time; padding masked, no positional encoding.'})
    rows.to_csv(out / 'manuscripts.csv', index = False)
    assignments.to_csv(out / 'folds.csv', index = False)
    np.savez_compressed(out / 'temporal_inputs.npz', id = ids, times = times, shuffled_times = shuffled,
                        valid = valid, permutation = permutation, neighbour_id = neighbour_ids)
    for name in CONFIGURATIONS:
        (out / name).mkdir()
    time_tensor = torch.tensor(times, dtype = torch.float32, device = args.device)
    shuffled_tensor = torch.tensor(shuffled, dtype = torch.float32, device = args.device)
    valid_tensor = torch.tensor(valid, dtype = torch.bool, device = args.device)
    predictions, losses, parameters = [], [], []
    reload_max_error = 0.0
    for repeat in sorted(assignments['repeat'].unique()):
        assigned = assignments[assignments['repeat'] == repeat].set_index('id').loc[ids, 'fold'].to_numpy()
        for fold in sorted(np.unique(assigned)):
            train, test = np.flatnonzero(assigned != fold), np.flatnonzero(assigned == fold)
            if set(rows.iloc[train]['group']) & set(rows.iloc[test]['group']):
                raise ValueError('A title group crosses training and test folds.')
            dimension = min(args.components, len(train) - 1, query.shape[1])
            if dimension < 1:
                raise ValueError('Insufficient training queries for PCA.')
            pca = PCA(n_components = dimension, svd_solver = 'full').fit(query[train])
            scaler = StandardScaler().fit(pca.transform(query[train]))
            projected = np.zeros((len(rows), mask.shape[1] + 1, dimension), dtype = np.float32)
            projected[:, -1] = scaler.transform(pca.transform(query))
            if mask.any():
                projected[:, :-1][mask] = scaler.transform(pca.transform(neighbours[mask]))
            tokens = torch.tensor(projected, device = args.device)
            target_mean, target_scale = float(y[train].mean()), float(y[train].std())
            target_scale = target_scale if target_scale > 0 else 1.0
            target = torch.tensor((y[train] - target_mean) / target_scale, dtype = torch.float32, device = args.device)
            fold_name = f'repeat_{repeat}_fold_{fold}'
            projection_dir = out / 'preprocessing' / fold_name
            projection_dir.mkdir(parents = True)
            np.savez_compressed(projection_dir / 'projection.npz', pca_mean = pca.mean_, pca_components = pca.components_,
                                feature_mean = scaler.mean_, feature_scale = scaler.scale_, target_mean = target_mean,
                                target_scale = target_scale, train_indices = train, test_indices = test)
            for name, switches in CONFIGURATIONS.items():
                # Reset initialisation and dropout seeds identically across all arms in this fold.
                torch.manual_seed(args.seed + int(repeat) * 1000 + int(fold))
                model_config = dict(dimension = dimension, width = args.width, heads = args.heads, layers = args.layers,
                                    dropout = args.dropout, frequencies = args.frequencies, min_period = args.min_period,
                                    max_period = args.max_period, absolute_scale = args.absolute_scale,
                                    learn_frequencies = bool(args.learn_frequencies),
                                    **{key: value for key, value in switches.items() if key != 'shuffle'})
                model = TemporalTransformerRegressor(**model_config).to(args.device)
                parameters.append({'repeat': int(repeat), 'fold': int(fold), 'configuration': name,
                                   'allocated_parameters': sum(parameter.numel() for parameter in model.parameters())})
                dates_tensor = shuffled_tensor if switches['shuffle'] else time_tensor
                optimiser = torch.optim.AdamW(model.parameters(), lr = args.learning_rate, weight_decay = args.weight_decay)
                model.train()
                for epoch in range(args.epochs):
                    optimiser.zero_grad()
                    loss = torch.nn.functional.mse_loss(model(tokens[train], dates_tensor[train], valid_tensor[train]), target)
                    if not torch.isfinite(loss):
                        raise ValueError(f'Non-finite loss: {name}/{fold_name}.')
                    loss.backward()
                    optimiser.step()
                    losses.append({'configuration': name, 'repeat': int(repeat), 'fold': int(fold),
                                   'epoch': epoch + 1, 'training_mse_standardised': float(loss.detach().cpu())})
                model.eval()
                with torch.inference_mode():
                    estimates = model(tokens[test], dates_tensor[test], valid_tensor[test]).cpu().numpy() * target_scale + target_mean
                if not np.isfinite(estimates).all():
                    raise ValueError('Non-finite held-out predictions.')
                checkpoint = out / name / fold_name
                checkpoint.mkdir()
                torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, checkpoint / 'model.pt')
                write_json(checkpoint / 'model_config.json', model_config)
                # Reload each checkpoint on the evaluation device and verify saved predictions.
                restored = TemporalTransformerRegressor(**model_config).to(args.device)
                restored.load_state_dict(torch.load(checkpoint / 'model.pt', map_location = args.device, weights_only = True))
                restored.eval()
                with torch.inference_mode():
                    replay = restored(tokens[test], dates_tensor[test], valid_tensor[test]).cpu().numpy() * target_scale + target_mean
                np.testing.assert_allclose(replay, estimates, atol = 2e-5, rtol = 1e-4)
                reload_max_error = max(reload_max_error, float(np.max(abs(replay - estimates))))
                predictions.extend({'id': ids[i], 'subset': rows.iloc[i]['subset'], 'repeat': int(repeat), 'fold': int(fold),
                                    'configuration': name, 'ORIGINALITY': float(y[i]), 'prediction': float(value)} for i, value in zip(test, estimates))
            predictions.extend({'id': ids[i], 'subset': rows.iloc[i]['subset'], 'repeat': int(repeat), 'fold': int(fold),
                                'configuration': 'training_mean', 'ORIGINALITY': float(y[i]), 'prediction': target_mean} for i in test)
            log(f'{fold_name}: all {len(CONFIGURATIONS)} configurations trained and checkpoint reloads verified.')

    # Save per-arm artefacts and shared comparison tables, including within-venue estimates.
    table = pd.DataFrame(predictions)
    table.to_csv(out / 'predictions.csv', index = False)
    loss_table = pd.DataFrame(losses)
    loss_table.to_csv(out / 'training_losses.csv', index = False)
    pd.DataFrame(parameters).to_csv(out / 'parameter_counts.csv', index = False)
    records = []
    for (repeat, name), group in table.groupby(['repeat', 'configuration']):
        for subset, part in [('all', group), *list(group.groupby('subset'))]:
            records.append({'repeat': int(repeat), 'configuration': name, 'group': subset,
                            **metrics(part['ORIGINALITY'].to_numpy(), part['prediction'].to_numpy(), regression = True)})
    scores = pd.DataFrame(records)
    scores.to_csv(out / 'metrics.csv', index = False)
    aggregate = scores.groupby(['group', 'configuration'])[['mae', 'rmse', 'pearson', 'spearman']].agg(['mean', 'std'])
    aggregate.to_csv(out / 'metrics_summary.csv')
    for name in CONFIGURATIONS:
        table[table['configuration'] == name].to_csv(out / name / 'predictions.csv', index = False)
        scores[scores['configuration'] == name].to_csv(out / name / 'metrics.csv', index = False)
        loss_table[loss_table['configuration'] == name].to_csv(out / name / 'training_losses.csv', index = False)
    pivot = table.pivot(index = ['repeat', 'id', 'subset', 'ORIGINALITY'], columns = 'configuration', values = 'prediction').reset_index()
    paired = []
    comparisons = [(name, 'semantic_only') for name in CONFIGURATIONS if name != 'semantic_only']
    comparisons += [('relative_time', 'relative_shuffled'), ('absolute_time', 'absolute_shuffled'), ('combined_time', 'combined_shuffled')]
    for name, control in comparisons:
        for _, row in pivot.iterrows():
            paired.append({'id': row['id'], 'subset': row['subset'], 'repeat': row['repeat'], 'configuration': name, 'control': control,
                           'absolute_error_difference': abs(row[name] - row['ORIGINALITY']) - abs(row[control] - row['ORIGINALITY']),
                           'squared_error_difference': (row[name] - row['ORIGINALITY']) ** 2 - (row[control] - row['ORIGINALITY']) ** 2})
    pd.DataFrame(paired).to_csv(out / 'paired_errors.csv', index = False)
    names = ['training_mean', *CONFIGURATIONS]
    groups = ['all', *sorted(rows['subset'].unique())]
    fig, axes = plt.subplots(len(groups), 3, figsize = (16, 4 * len(groups)), layout = 'constrained', squeeze = False)
    for row_index, group in enumerate(groups):
        for ax, metric in zip(axes[row_index], ('mae', 'rmse', 'spearman')):
            for index, name in enumerate(names):
                values = scores.loc[(scores['group'] == group) & (scores['configuration'] == name), metric]
                ax.scatter(np.full(len(values), index), values)
            ax.set_xticks(range(len(names)), names, rotation = 55, ha = 'right')
            ax.set(title = group, ylabel = metric.upper() if metric != 'spearman' else 'Spearman')
    fig.savefig(out / 'comparison.png', dpi = 180)
    plt.close(fig)
    note = ('Exploratory comparison on previously inspected manuscripts. Repeat variation is not an independent confidence interval. '
            'Absolute query year is confounded with venue; cutoffs are approximate. The time-only arm uses ages of semantically retrieved neighbours, so it is not independent of semantic retrieval. '
            'Shuffling breaks neighbour content/date alignment, preserves each age multiset and leaves the query year intact; it cannot remove venue/year effects. '
            'All configurations share training-query-only PCA and allocated architecture, but enabled branches differ in effective capacity. '
            'Fixed training epochs; no test-driven model selection or mandatory recency decay.\n')
    (out / 'summary.txt').write_text(aggregate.to_string() + '\n\n' + note)
    write_json(out / 'validation.json', {'checkpoint_reloads': len(parameters), 'max_prediction_error': reload_max_error,
                                        'checks': ['source hashes and label alignment', 'strictly prior retrieval dates',
                                                   'complete source folds', 'title-group separation', 'finite predictions', 'checkpoint reloads']})
    write_json(out / 'COMPLETE.json', {'records': len(rows), 'configurations': len(CONFIGURATIONS),
                                     'fold_evaluations': len(parameters), 'elapsed_seconds': time.monotonic() - started})
    (out / 'INCOMPLETE').unlink()
    log(scores[scores['group'] == 'all'].groupby('configuration')[['mae', 'rmse', 'spearman']].mean().to_string())
    log(f'Temporal Transformer experiment complete: {out}', 'OK')
    return out


# [Main] Launch every configuration using the same setup
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Compare modular temporal Transformer configurations on one completed retrieval run.')
    for name, value in [('source_run', SOURCE_RUN), ('submissions', SUBMISSIONS), ('results_root', RESULTS_ROOT)]:
        parser.add_argument('--' + name.replace('_', '-'), type = Path, default = Path(value))
    for name, value in [('components', COMPONENTS), ('width', WIDTH), ('heads', HEADS), ('layers', LAYERS), ('dropout', DROPOUT),
                         ('time_origin', TIME_ORIGIN), ('days_per_year', DAYS_PER_YEAR), ('absolute_scale', ABSOLUTE_SCALE),
                         ('frequencies', FREQUENCIES), ('min_period', MIN_PERIOD), ('max_period', MAX_PERIOD), ('learn_frequencies', LEARN_FREQUENCIES),
                         ('seed', SEED), ('epochs', EPOCHS), ('learning_rate', LEARNING_RATE), ('weight_decay', WEIGHT_DECAY), ('device', DEVICE)]:
        parser.add_argument('--' + name.replace('_', '-'), type = type(value), default = value)
    run(parser.parse_args())

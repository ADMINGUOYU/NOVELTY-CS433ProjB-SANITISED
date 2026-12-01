# file: naive_nn_baseline.py
# Compare query-only mean, ridge and small MLP predictions using repeated grouped cross-validation
# run with `python -m models.novelty_nlp.models.v0_naive_predictor.experiments.naive_nn_baseline`

from __future__ import annotations

# [SETUP] ====================================
SOURCE_RUN = './results/novelty_nlp/v0_naive_predictor/<your run>'
SUBMISSIONS = './data/novelty_nlp/peerread/submissions.csv'
RESULTS_ROOT = './results'
FOLDS = 5
REPEATS = 3
SEED = 433
COMPONENTS = 32
RIDGE_ALPHA = 100.0
HIDDEN = 16
DROPOUT = 0.2
EPOCHS = 150
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.01
DEVICE = 'cuda'
# ============================================

# import libraries
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn, Tensor
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from models.novelty_nlp.modules.evaluation import load_queries, make_folds, metrics
from models.novelty_nlp.modules.runtime import create_run, write_json
from utility.logging import log
from utility.packer import file_digest


# [Class] NoveltyRegressor - one hidden layer with dropout
class NoveltyRegressor(nn.Module):

    def __init__(self, dimension: int, hidden: int = 16, dropout: float = 0.2) -> None:
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(dimension, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, values: Tensor) -> Tensor:
        return self.layers(values).squeeze(-1)


# [Function] Train on each outer training partition and predict its untouched held-out manuscripts
def run(args: argparse.Namespace) -> Path:
    if min(args.components, args.hidden, args.epochs) < 1 or not 0 <= args.dropout < 1:
        raise ValueError('Invalid architecture or training settings.')
    if not all(np.isfinite(value) and value > 0 for value in (args.ridge_alpha, args.learning_rate, args.weight_decay)):
        raise ValueError('Regularisation and learning rate must be finite and positive.')
    x, rows = load_queries(args.source_run, args.submissions)
    y = rows['ORIGINALITY'].to_numpy(dtype = float)
    folds = make_folds(rows, args.folds, args.repeats, args.seed)
    out = create_run(args.results_root, 'v0_naive_predictor', 'naive_nn_baseline')
    write_json(out / 'run_config.json', {**vars(args), 'embedding_sha256': file_digest(args.source_run / 'submission_embeddings.npz'),
                                        'source_config': json.loads((args.source_run / 'run_config.json').read_text()),
                                        'protocol': 'Fixed hyperparameters; no outer-test tuning or early stopping. Original PeerRead splits are replaced by repeated grouped CV.'})
    folds.to_csv(out / 'folds.csv', index = False)
    rows[['id', 'subset', 'split', 'group', 'ORIGINALITY']].to_csv(out / 'manuscripts.csv', index = False)
    predictions, losses = [], []
    for repeat in range(args.repeats):
        assignment = folds[folds['repeat'] == repeat].set_index('id').loc[rows['id'], 'fold'].to_numpy()
        for fold in range(args.folds):
            train, test = np.flatnonzero(assignment != fold), np.flatnonzero(assignment == fold)
            # PCA and scaling are fitted exclusively within this training partition.
            pca = PCA(n_components = min(args.components, len(train) - 1, x.shape[1]), svd_solver = 'full')
            scaler = StandardScaler()
            training = scaler.fit_transform(pca.fit_transform(x[train])).astype(np.float32)
            testing = scaler.transform(pca.transform(x[test])).astype(np.float32)
            target_mean, target_scale = float(y[train].mean()), float(y[train].std())
            target_scale = target_scale if target_scale > 0 else 1.0
            target = ((y[train] - target_mean) / target_scale).astype(np.float32)
            ridge = Ridge(alpha = args.ridge_alpha).fit(training, target)
            torch.manual_seed(args.seed + repeat * args.folds + fold)
            model = NoveltyRegressor(training.shape[1], args.hidden, args.dropout).to(args.device)
            optimiser = torch.optim.AdamW(model.parameters(), lr = args.learning_rate, weight_decay = args.weight_decay)
            inputs = torch.from_numpy(training).to(args.device)
            labels = torch.from_numpy(target).to(args.device)
            # Fixed-epoch full-batch training; no held-out score influences optimisation.
            model.train()
            for epoch in range(args.epochs):
                optimiser.zero_grad()
                loss = torch.nn.functional.mse_loss(model(inputs), labels)
                if not torch.isfinite(loss):
                    raise ValueError('Non-finite training loss.')
                loss.backward()
                optimiser.step()
                losses.append({'repeat': repeat, 'fold': fold, 'epoch': epoch + 1, 'training_mse_standardised': float(loss.detach().cpu())})
            model.eval()
            with torch.no_grad():
                neural = model(torch.from_numpy(testing).to(args.device)).cpu().numpy() * target_scale + target_mean
            estimates = {'training_mean': np.full(len(test), target_mean),
                         'ridge': ridge.predict(testing) * target_scale + target_mean, 'mlp': neural}
            for method, values in estimates.items():
                for index, value in zip(test, values):
                    predictions.append({'id': rows.iloc[index]['id'], 'subset': rows.iloc[index]['subset'],
                                        'repeat': repeat, 'fold': fold, 'method': method,
                                        'ORIGINALITY': y[index], 'prediction': float(value)})
            # Save portable numeric preprocessing, ridge coefficients and CPU PyTorch state.
            checkpoint = out / f'repeat_{repeat}_fold_{fold}'
            checkpoint.mkdir()
            np.savez_compressed(checkpoint / 'preprocessing.npz', pca_mean = pca.mean_, pca_components = pca.components_,
                                feature_mean = scaler.mean_, feature_scale = scaler.scale_, target_mean = target_mean,
                                target_scale = target_scale, ridge_coef = ridge.coef_, ridge_intercept = ridge.intercept_)
            torch.save({name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}, checkpoint / 'mlp.pt')
            log(f'Repeat {repeat + 1}/{args.repeats}, fold {fold + 1}/{args.folds}: trained {len(train)}, evaluated {len(test)}.')
    table = pd.DataFrame(predictions)
    table.to_csv(out / 'predictions.csv', index = False)
    pd.DataFrame(losses).to_csv(out / 'training_losses.csv', index = False)
    results = []
    for (repeat, method), group in table.groupby(['repeat', 'method']):
        for name, part in [('all', group), *list(group.groupby('subset'))]:
            results.append({'repeat': int(repeat), 'method': method, 'group': name,
                            **metrics(part['ORIGINALITY'].to_numpy(), part['prediction'].to_numpy(), regression = True)})
    summary = pd.DataFrame(results)
    summary.to_csv(out / 'metrics.csv', index = False)
    aggregate = summary.groupby(['group', 'method'])[['mae', 'rmse', 'pearson', 'spearman']].agg(['mean', 'std'])
    aggregate.to_csv(out / 'metrics_across_repeats.csv')
    # Plot repeat-level errors, not inflated confidence intervals over repeated manuscripts.
    fig, axes = plt.subplots(1, 2, figsize = (9, 4), layout = 'constrained')
    overall = summary[summary['group'] == 'all']
    for ax, metric in zip(axes, ('mae', 'spearman')):
        for index, method in enumerate(('training_mean', 'ridge', 'mlp')):
            values = overall[overall['method'] == method][metric]
            ax.scatter(np.full(len(values), index), values, label = method)
        ax.set_xticks(range(3), ['Mean', 'Ridge', 'MLP'])
        ax.set(ylabel = metric.upper() if metric == 'mae' else 'Spearman correlation', title = 'Out-of-fold predictions')
    fig.savefig(out / 'comparison.png', dpi = 180)
    plt.close(fig)
    (out / 'summary.txt').write_text(aggregate.to_string() + '\n\nRepeat standard deviations measure split/initialisation sensitivity, not independent-sample confidence intervals. Small-sample exploratory results; ORIGINALITY is the novelty proxy. Hyperparameters were fixed before evaluation; do not tune against these outer results. Frozen encoder pretraining may overlap historical papers.\n')
    write_json(out / 'COMPLETE.json', {'records': len(rows), 'folds': args.folds, 'repeats': args.repeats})
    (out / 'INCOMPLETE').unlink()
    log(f'Query-only comparison complete: {out}', 'OK')
    return out


# [Main] Configure fixed experiments
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Query-only ridge and small MLP novelty baselines.')
    for name, value in [('source_run', SOURCE_RUN), ('submissions', SUBMISSIONS), ('results_root', RESULTS_ROOT)]:
        parser.add_argument('--' + name.replace('_', '-'), type = Path, default = Path(value))
    for name, value in [('folds', FOLDS), ('repeats', REPEATS), ('seed', SEED), ('components', COMPONENTS), ('hidden', HIDDEN), ('epochs', EPOCHS),
                         ('ridge_alpha', RIDGE_ALPHA), ('dropout', DROPOUT), ('learning_rate', LEARNING_RATE), ('weight_decay', WEIGHT_DECAY), ('device', DEVICE)]:
        parser.add_argument('--' + name.replace('_', '-'), type = type(value), default = value)
    run(parser.parse_args())

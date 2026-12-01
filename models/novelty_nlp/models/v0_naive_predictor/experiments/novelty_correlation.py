# file: novelty_correlation.py
# Analyse submission embedding axes against their labelled novelty scores
# run with `python -m models.novelty_nlp.models.v0_naive_predictor.experiments.novelty_correlation`

# import for type hinting
from __future__ import annotations

# [SETUP] ===============================================================
DEFAULTS = {
    'encoder_assets': './data/novelty_nlp/openalex_tagger_v3',
    'device': 'cuda',
    'doc_type': 'Journal',
    'results_root': './results',
    'components': 20,
    'batch_size': 8,
    'plot_rows': 5000,
    'seed': 42,
}
# =======================================================================

# import libraries
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from models.novelty_nlp.dataset.peerread.dataset import PeerReadDataset
from models.novelty_nlp.modules.encoder import Encoder
from models.novelty_nlp.modules.runtime import create_run, write_json
from utility.logging import log


# [Main] Encode submissions, fit PCA, then compare coordinates with their labels
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Correlate submission embeddings with their ORIGINALITY labels.')
    parser.add_argument('--submissions', type = Path, default = Path('./data/novelty_nlp/peerread/submissions.csv'))
    for name, value in DEFAULTS.items():
        parser.add_argument('--' + name.replace('_', '-'), type = type(value), default = value)
    args = parser.parse_args()
    if min(args.components, args.batch_size, args.plot_rows) < 1:
        raise ValueError('Component, batch and plot limits must be positive.')
    out = create_run(args.results_root, 'v0_naive_predictor', 'novelty_correlation')
    encoder = Encoder(args.encoder_assets, device = args.device, doc_type = args.doc_type)
    config = {'encoder': 'openalex_torch', 'assets': args.encoder_assets, 'doc_type': args.doc_type}
    identifiers, labels, skipped = [], [], []
    with (out / 'embedding_buffer.dat').open('wb') as buffer:
        for batch in PeerReadDataset(args.submissions).batches(args.batch_size):
            # Match the pipeline's query-text eligibility; keep an exclusion audit.
            skipped.extend(row['id'] for row in batch if not row['title'].strip() or not row['abstract'].strip())
            batch = [row for row in batch if row['title'].strip() and row['abstract'].strip()]
            if not batch:
                continue
            vectors = encoder.encode(batch)
            vectors.astype(np.float32).tofile(buffer)
            # Labels are read after encoding and never enter the encoder.
            for record in batch:
                identifiers.append(record['id'])
                try:
                    label = float(record.get('ORIGINALITY', ''))
                except (TypeError, ValueError):
                    label = float('nan')
                labels.append(label if np.isfinite(label) else float('nan'))
            log(f'Encoded {len(identifiers)} submissions.')
    write_json(out / 'excluded_records.json', {'missing_title_or_abstract': skipped})
    if not identifiers:
        raise ValueError('No submissions were found.')
    embeddings = np.memmap(out / 'embedding_buffer.dat', dtype = np.float32, mode = 'r',
                           shape = (len(identifiers), encoder.dimension))
    identifiers = np.asarray(identifiers, dtype = str)
    labels = np.asarray(labels, dtype = np.float64)
    del encoder
    if embeddings.ndim != 2 or labels.ndim != 1 or identifiers.ndim != 1 or len(embeddings) != len(labels) or len(labels) != len(identifiers):
        raise ValueError('Embeddings, submission IDs and novelty labels must have aligned rows.')
    if len(embeddings) < 3 or not np.isfinite(embeddings).all():
        raise ValueError('At least three finite embedding rows are required.')
    if len(set(identifiers)) != len(identifiers):
        raise ValueError('Submission IDs must be unique.')
    labels = np.where(np.isfinite(labels), labels, np.nan)
    np.savez_compressed(out / 'submission_embeddings.npz', embeddings = embeddings, id = identifiers, ORIGINALITY = labels)
    write_json(out / 'experiment_config.json', {**{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                                               'records': len(labels), 'labelled_records': int(np.isfinite(labels).sum()),
                                               'model': config, 'pca_preprocessing': 'Centre only; no feature standardisation.'})

    # Accumulate covariance in batches to avoid another full-size embedding matrix.
    # Fit PCA without labels on all submissions, including those without novelty labels.
    dimension = embeddings.shape[1]
    mean = np.zeros(dimension, dtype = np.float64)
    for start in range(0, len(embeddings), 128):
        mean += np.asarray(embeddings[start:start + 128], dtype = np.float64).sum(axis = 0)
    mean /= len(embeddings)
    covariance = np.zeros((dimension, dimension), dtype = np.float64)
    for start in range(0, len(embeddings), 128):
        centred = np.asarray(embeddings[start:start + 128], dtype = np.float64) - mean
        covariance += centred.T @ centred
    eigenvalues, directions = np.linalg.eigh(covariance / (len(embeddings) - 1))
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0)
    directions = directions[:, order]
    tolerance = eigenvalues[0] * max(embeddings.shape) * np.finfo(np.float64).eps
    count = min(args.components, len(embeddings) - 1, int((eigenvalues > tolerance).sum()))
    if count == 0:
        raise ValueError('All embeddings are identical; PCA has no varying axes to analyse.')
    directions = directions[:, :count]
    # Fix the sign convention for reproducible plots; the sign itself has no scientific meaning.
    signs = np.sign(directions[np.abs(directions).argmax(axis = 0), np.arange(count)])
    directions *= signs
    ratios = eigenvalues[:count] / eigenvalues.sum()
    scores = np.empty((len(embeddings), count), dtype = np.float64)
    for start in range(0, len(embeddings), 128):
        scores[start:start + 128] = (embeddings[start:start + 128] - mean) @ directions
    np.savez_compressed(out / 'pca_model.npz', mean = mean, components = directions.T,
                        explained_variance = eigenvalues[:count], explained_variance_ratio = ratios)
    with (out / 'pca_coordinates.csv').open('w', newline = '') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id', 'ORIGINALITY', *[f'PC{i + 1}' for i in range(count)]])
        for identifier, label, row in zip(identifiers, labels, scores):
            writer.writerow([identifier, label if np.isfinite(label) else '', *row])
    log(f'Fitted {count} PCA axes; variance coverage = {ratios.sum():.1%}.')

    # First plot variance coverage, then correlate each axis with aligned novelty labels.
    fig, ax = plt.subplots(figsize = (8, 4), layout = 'constrained')
    ax.bar(np.arange(1, count + 1), ratios, label = 'Individual')
    ax.plot(np.arange(1, count + 1), ratios.cumsum(), marker = '.', label = 'Cumulative')
    ax.set(xlabel = 'Principal component', ylabel = 'Fraction of embedding variance', title = 'Submission embedding PCA')
    ax.legend()
    fig.savefig(out / 'pca_variance.png', dpi = 180)
    plt.close(fig)
    paired = np.isfinite(labels)
    results = []
    for index in range(count):
        x, y = scores[paired, index], labels[paired]
        status = 'ok'
        pearson, spearman = None, None
        if len(y) < 3:
            status = 'insufficient_labels'
        elif np.ptp(x) == 0 or np.ptp(y) == 0:
            status = 'constant_values'
        else:
            pearson = float(pearsonr(x, y).statistic)
            spearman = float(spearmanr(x, y).statistic)
        results.append({'component': f'PC{index + 1}', 'variance_ratio': float(ratios[index]),
                        'cumulative_variance': float(ratios[:index + 1].sum()), 'paired_records': len(y),
                        'pearson': pearson, 'spearman': spearman, 'status': status})
    with (out / 'axis_correlations.csv').open('w', newline = '') as stream:
        writer = csv.DictWriter(stream, fieldnames = list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    write_json(out / 'axis_correlations.json', {'axes': results})
    fig, ax = plt.subplots(figsize = (10, 4), layout = 'constrained')
    for offset, metric in [(-0.18, 'pearson'), (0.18, 'spearman')]:
        ax.bar(np.arange(count) + offset, [row[metric] if row[metric] is not None else np.nan for row in results],
               width = 0.35, label = metric.capitalize())
    ax.set_xticks(np.arange(count), [row['component'] for row in results], rotation = 90)
    ax.set(ylim = (-1, 1), ylabel = 'Correlation with ORIGINALITY', title = 'PCA axes and labelled novelty')
    if not any(row['status'] == 'ok' for row in results):
        ax.text(0.5, 0.5, 'Correlations unavailable: insufficient or constant labels', transform = ax.transAxes, ha = 'center')
    ax.axhline(0, color = 'grey', linewidth = 0.7)
    ax.legend()
    fig.savefig(out / 'axis_correlations.png', dpi = 180)
    plt.close(fig)

    # Show the first two axes in a common plane coloured by the submission novelty label.
    rng = np.random.default_rng(args.seed)
    labelled_rows = np.flatnonzero(paired)
    points = rng.choice(labelled_rows, min(args.plot_rows, len(labelled_rows)), replace = False)
    if count >= 2 and len(points):
        fig, ax = plt.subplots(figsize = (7, 5), layout = 'constrained')
        scatter = ax.scatter(scores[points, 0], scores[points, 1], c = labels[points], cmap = 'viridis', s = 18, alpha = 0.65)
        fig.colorbar(scatter, ax = ax, label = 'ORIGINALITY')
        ax.set(xlabel = f'PC1 ({ratios[0]:.1%})', ylabel = f'PC2 ({ratios[1]:.1%})', title = 'Submission embeddings coloured by novelty')
        fig.savefig(out / 'pca_novelty.png', dpi = 180)
        plt.close(fig)
    usable = [index for index, row in enumerate(results) if row['spearman'] is not None]
    conclusion = 'No axis has enough non-constant labelled pairs for a correlation.'
    if usable:
        best = max(usable, key = lambda index: abs(results[index]['spearman']))
        row = results[best]
        conclusion = f"Largest inspected absolute rank association: {row['component']}, Spearman = {row['spearman']:.3f}, Pearson = {row['pearson']:.3f}, n = {row['paired_records']}."
        fig, ax = plt.subplots(figsize = (7, 5), layout = 'constrained')
        ax.scatter(scores[points, best], labels[points], s = 18, alpha = 0.5)
        ax.set(xlabel = row['component'], ylabel = 'ORIGINALITY', title = 'Strongest inspected PCA association (exploratory)')
        fig.savefig(out / 'strongest_axis.png', dpi = 180)
        plt.close(fig)
    summary = (f'Submissions: {len(labels)}; finite novelty labels: {paired.sum()}; PCA variance coverage: {ratios.sum():.1%}.\n\n'
               + conclusion + '\n\n'
               'Each embedding and ORIGINALITY belong to the same submission. Labels never enter the encoder or PCA fit. PCA centres the pipeline embeddings without scaling individual dimensions. No dictionary papers or retrieval scores are used.\n\n'
               'Pearson measures linear association; Spearman measures rank association with ties handled. PCA signs are arbitrary. The strongest axis was selected on these same labels, so its association is exploratory and may be optimistic.\n\n'
               'PCA captures variance, not necessarily novelty. Weak associations on leading axes do not rule out novelty information elsewhere or nonlinear relationships. These results do not establish semantic purity, causation or held-out prediction quality. Fit PCA and choose axes on training data before any predictive evaluation.\n\n'
               'ORIGINALITY is interpreted as novelty for this experiment. Pooled associations may reflect venue differences; this is exploratory analysis, not held-out prediction.\n')
    (out / 'summary.txt').write_text(summary)

    # Remove temporary storage after saving the analysis results.
    del embeddings
    if (out / 'embedding_buffer.dat').exists():
        (out / 'embedding_buffer.dat').unlink()
    write_json(out / 'COMPLETE.json', {'experiment': 'novelty_correlation', 'records': len(labels),
                                      'labelled_records': int(paired.sum()), 'components': count})
    (out / 'INCOMPLETE').unlink()
    log(summary)
    log(f'Experiment complete: {out}', 'OK')

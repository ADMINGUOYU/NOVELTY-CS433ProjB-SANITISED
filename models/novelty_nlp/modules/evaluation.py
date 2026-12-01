# file: evaluation.py
# Shared cached query inputs, manuscript-grouped folds and descriptive metrics

from __future__ import annotations

# import libraries
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import StratifiedGroupKFold
from models.novelty_nlp.dataset.peerread.dataset import PeerReadDataset
from utility.packer import file_digest


# [Function] Align labels by manuscript ID and validate the frozen embedding cache
def load_queries(source_run: Path, submissions: Path) -> tuple[np.ndarray, pd.DataFrame]:
    if not (source_run / 'COMPLETE.json').is_file():
        raise ValueError('A completed naive pipeline run is required.')
    config = json.loads((source_run / 'run_config.json').read_text())
    if file_digest(submissions) != config['submissions_sha256']:
        raise ValueError('PeerRead input differs from the embedding source run.')
    source = {row['id']: row for row in PeerReadDataset(submissions)}
    with np.load(source_run / 'submission_embeddings.npz', allow_pickle = False) as cache:
        ids = cache['id'].astype(str)
        x = cache['embeddings'].copy()
        labels = cache['ORIGINALITY'].copy()
    if len(set(ids)) != len(ids) or x.shape != (len(ids), 1024) or not np.isfinite(x).all():
        raise ValueError('Invalid or misaligned embedding cache.')
    rows = pd.DataFrame([source[identifier] for identifier in ids])
    y = np.asarray([value if value is not None else np.nan for value in rows['ORIGINALITY']], dtype = float)
    if not np.allclose(y, labels, equal_nan = True):
        raise ValueError('Cached labels do not match the source manuscripts.')
    keep = np.isfinite(y)
    rows = rows.loc[keep].reset_index(drop = True)
    rows['group'] = [re.sub(r'\W+', '', title.casefold()) or identifier for title, identifier in zip(rows['title'], rows['id'])]
    return x[keep], rows


# [Function] Group identical normalised titles and balance venues without using target scores
def make_folds(rows: pd.DataFrame, folds: int, repeats: int, seed: int) -> pd.DataFrame:
    if folds < 2 or repeats < 1 or rows['group'].nunique() < folds:
        raise ValueError('Insufficient manuscripts or invalid fold configuration.')
    assignments = []
    for repeat in range(repeats):
        splitter = StratifiedGroupKFold(n_splits = folds, shuffle = True, random_state = seed + repeat)
        for fold, (train, test) in enumerate(splitter.split(rows, rows['subset'], groups = rows['group'])):
            assert not set(rows.iloc[train]['group']) & set(rows.iloc[test]['group'])
            assignments.extend({'id': rows.iloc[index]['id'], 'repeat': repeat, 'fold': fold} for index in test)
    return pd.DataFrame(assignments)


# [Function] Correlations for indices; regression errors only for reviewer-scale predictions
def metrics(target: np.ndarray, prediction: np.ndarray, regression: bool = False) -> dict:
    valid = len(target) >= 3 and np.ptp(target) > 0 and np.ptp(prediction) > 0
    result = {'records': len(target),
              'pearson': float(pearsonr(target, prediction).statistic) if valid else None,
              'spearman': float(spearmanr(target, prediction).statistic) if valid else None}
    if regression:
        result.update({'mae': float(np.abs(target - prediction).mean()),
                       'rmse': float(np.sqrt(np.square(target - prediction).mean()))})
    return result

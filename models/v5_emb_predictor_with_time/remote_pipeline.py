# file: remote_pipeline.py
# Encode private submissions, retrieve public context and compare temporal regressors
# run with `python -m models.v5_emb_predictor_with_time.remote_pipeline`

# for type hinting
from __future__ import annotations

# [SETUP] ====================================
# Retrieval settings
TOP_K = 10
MIN_PRIOR = 50
CHUNK_SIZE = 256

# k-fold cross-validation
FOLDS = 5
# validation repeats
REPEATS = 3
# random seed
SEED = 433
# NOTE: to reduce overhead, each single paper embedding used PCA dimension reduction
# NOTE: PCA fit on the training fold
COMPONENTS = 32
# Network hyperparameters
WIDTH = 32
HEADS = 2
LAYERS = 1
DROPOUT = 0.2
ABSOLUTE_SCALE = 10.0
FREQUENCIES = 4
MIN_PERIOD = 1.0
MAX_PERIOD = 64.0
LEARN_FREQUENCIES = True
# Temporal hyperparameters
TIME_ORIGIN = '2000-01-01'
DAYS_PER_YEAR = 365.25
# Training hyperparameters
EPOCHS = 150
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.01
# Device settings
DEVICE = 'cpu'
MEMORY_GIB = 2.0

# output root directory for the results
# YOU DON'T NEED TO CHANGE THIS
RESULTS_ROOT = './results'
# CONFIG path
# YOU DON'T NEED TO CHANGE THIS
CONFIG_PATH = './run_config.json'

# HF / transformers model cache directory
CACHE_PATH = './data/cache'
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
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dataset.submissions.dataset import SubmissionDataset
from models.v5_emb_predictor_with_time.modules.encoder import Encoder
from models.v5_emb_predictor_with_time.network import TemporalTransformerRegressor
from models.v5_emb_predictor_with_time.runtime import create_run, limit_memory, memory_report, write_json
from utility.database import Database
from utility.logging import log
from utility.packer import verify_manifest


# all configurations of the model to run (contains configurable switches of our model)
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


# [Function] Calculate descriptive regression errors and correlations
def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    valid = len(actual) >= 3 and np.ptp(actual) > 0 and np.ptp(predicted) > 0
    return {'n': len(actual),
            'mae': float(np.abs(actual - predicted).mean()),
            'rmse': float(np.sqrt(np.square(actual - predicted).mean())),
            'pearson': float(pearsonr(actual, predicted).statistic) if valid else None,
            'spearman': float(spearmanr(actual, predicted).statistic) if valid else None}


# [Function] create fold splits for k-fold validation
def make_folds(rows: pd.DataFrame, folds: int, repeats: int, seed: int) -> pd.DataFrame:
    if folds < 2 or repeats < 1 or rows['id'].nunique() < folds:
        raise ValueError('There must be at least two folds and one row per fold.')
    assignments = []
    groups = rows['id'].to_numpy()
    strata = rows['subset'].fillna('unknown').astype(str).to_numpy()
    for repeat in range(repeats):
        splitter = StratifiedGroupKFold(n_splits = folds, shuffle = True, random_state = seed + repeat)
        for fold, (_, test) in enumerate(splitter.split(rows, strata, groups = groups)):
            assignments.extend({'id': rows.iloc[index]['id'], 'repeat': repeat, 'fold': fold} for index in test)
    return pd.DataFrame(assignments)


# [Function] load private submissions (first-round submissions)
def load_submissions(submissions_path: Path) -> pd.DataFrame:
    # Manuscript fields are deduplicated; reviewer targets remain separate.
    dataset = SubmissionDataset(submissions_path)
    submissions = pd.DataFrame(list(dataset))
    reviews = pd.DataFrame(dataset.reviews(), columns = ['Id', 'Reviewer', 'Novelty'])
    # verify
    if not {'Id', 'Revision', 'Date'}.issubset(submissions.columns):
        raise ValueError('Submission metadata lacks its ID, revision number or submission date.')
    
    # filter to first-round submissions with valid novelty ratings and usable text
    first = submissions.loc[pd.to_numeric(submissions['Revision'], errors = 'coerce') == 0].copy()
    first = first.loc[first['id'].notna()].copy()
    first['id'] = first['id'].astype(str)
    first = first.loc[first['id'].str.strip().ne('')].drop_duplicates('id', keep = 'first')
    rows = first.copy()
    rows['date'] = pd.to_datetime(rows['Date'], format = 'mixed', errors = 'coerce', utc = True).dt.tz_convert(None)
    rows = rows.loc[rows['date'].notna()].copy()
    rows['reference_date'] = rows['date'].dt.year.astype(str) + '-01-01'
    rows['title'] = rows['title'].fillna('').astype(str).str.strip()
    rows['abstract'] = rows['abstract'].fillna('').astype(str).str.strip()
    rows['subset'] = rows.get('Type', pd.Series('unknown', index = rows.index)).fillna('unknown').astype(str)
    rows = rows.loc[rows['title'].ne('')].copy()

    # Average valid novelty ratings per manuscript; labels remain separate from encoder inputs.
    target = reviews.dropna(subset = ['Novelty']).groupby('Id')['Novelty'].mean().to_frame()
    
    # Use the aggregated reviewer target consistently, even when metadata contains another score field.
    rows = rows.drop(columns = ['Novelty'], errors = 'ignore')
    rows = rows.merge(target, left_on = 'id', right_index = True, how = 'inner', validate = 'one_to_one')
    rows = rows.reset_index(drop = True)
    if rows.empty:
        raise ValueError('No first-round submissions have both usable text and novelty ratings.')
    return rows


# [Function] (main) Run private encoding, dated retrieval and repeated fold evaluation
def run(args: argparse.Namespace) -> Path:

    # initialise and verify
    root = Path(__file__).resolve().parents[2]
    if min(args.folds, args.repeats, args.components, args.width, args.heads, args.layers, args.frequencies, args.epochs) < 1:
        raise ValueError('Fold, architecture and epoch settings must be positive.')
    if args.folds < 2 or args.seed < 0 or args.width % args.heads or not 0 <= args.dropout < 1:
        raise ValueError('Invalid fold, seed, attention or dropout setting.')
    if not 0 < args.min_period <= args.max_period or args.days_per_year <= 0 or args.absolute_scale <= 0:
        raise ValueError('Invalid time-scale settings.')
    if not all(np.isfinite(value) and value > 0 for value in (args.learning_rate, args.weight_decay)):
        raise ValueError('Training parameters must be finite and positive.')
    if not 1 <= args.top_k <= 10000 or args.min_prior < 1 or args.chunk_size < 1:
        raise ValueError('Invalid retrieval, minimum-prior or database chunk setting.')
    # limit memory usage
    limit_memory(args.memory_gib)
    # check local-side integrity
    if not (root / 'COMPLETE.json').is_file():
        raise ValueError('Run this script from a completed packed v5 bundle.')
    if (root / 'bundle_manifest.json').is_file():
        verify_manifest(root)

    # load configuration
    config = json.loads(args.config.read_text())

    # create a new run folder + record time
    output = create_run(args.results_root, 'remote')
    started = time.monotonic()

    # fetch all (private) submission
    rows = load_submissions(args.submissions)
    log(f'Prepared {len(rows):,} first-round submissions with reviewer novelty scores.')
    
    # setup encoder (using the LOCAL-saved configuration)
    encoder_info = config['encoder']
    encoder = Encoder(encoder_info['name'], root / encoder_info.get('snapshot', encoder_info.get('assets')),
                      device = args.device, cache = root / args.cache / 'hub')
    
    # loads the database (path in configuration)
    database = Database(root / config['database'], readonly = True, chunk_size = args.chunk_size)
    # verify that the database is public-only and uses the same encoder as the local run
    # NOTE: safe-guard that the database is not made on the private submissions
    if database.get_metadata('public_only') is not True or database.get_metadata('encoder') != encoder_info:
        database.close()
        raise ValueError('The packaged dictionary is not public-only or uses a different encoder.')

    # Encode only title and abstract text, then retrieve public papers strictly before each year-start cut-off
    # encode the private dataset to get the query embeddings
    query = encoder.encode(rows[['title', 'abstract']].to_dict('records'))
    if query.shape[1] != database.get_metadata('primary_dimension'):
        raise ValueError('Submission and public dictionary embedding dimensions differ.')
    # context is a 3D array of shape (submissions, top_k, embedding_dimension)
    contexts = np.zeros((len(rows), args.top_k, query.shape[1]), dtype = np.float32)
    # mask is a 2D boolean array of shape (submissions, top_k) -> indicates which neighbours are valid
    mask = np.zeros((len(rows), args.top_k), dtype = bool)
    # prior_counts is a 1D array of shape (submissions,) -> indicates how many prior papers exist before the cut-off
    prior_counts = np.zeros(len(rows), dtype = np.int64)
    # neighbour_ids is a 2D array of shape (submissions, top_k) -> indicates the IDs of the retrieved neighbours
    neighbour_ids = np.full((len(rows), args.top_k), '', dtype = object)
    # neighbour_dates is a 2D array of shape (submissions, top_k) -> indicates the publication dates of the retrieved neighbours
    neighbour_dates = np.full((len(rows), args.top_k), '', dtype = object)
    # persist the retrieved neighbours for reproducibility and inspection
    evidence_path = output / 'neighbours.jsonl'
    with evidence_path.open('w', encoding = 'utf-8') as evidence:
        # loop every submission and retrieve the top-k public papers strictly before the cut-off date
        for index, row in rows.iterrows():
            # NOTE: added, records the number of prior papers before the cut-off date for each submission
            #       later use 'min_prior' to filter out ones with too few prior papers
            # NOTE: cannot use original .query() method as that applied top-k limitation
            prior_counts[index] = database.connection.execute(
                'SELECT COUNT(*) FROM entries WHERE publication_date < ?', (row['reference_date'],)).fetchone()[0]
            # normally query the database
            found = database.query(query[index], top_k = args.top_k, before = row['reference_date'])
            # Rank by semantic similarity first, then present the selected papers in publication order
            found.sort(key = lambda item: (item['publication_date'], item['id']))
            # iterate all top-k found entries
            # populate the contexts, mask, neighbour_ids and neighbour_dates arrays with the retrieved neighbours
            for rank, item in enumerate(found):
                entry = database.get_entry(item['id'])
                contexts[index, rank] = entry['primary']
                mask[index, rank] = True
                neighbour_ids[index, rank] = item['id']
                neighbour_dates[index, rank] = item['publication_date']
            # write retrieval results (neighbours) to json record
            evidence.write(json.dumps({'id': row['id'], 'reference_date': row['reference_date'],
                                       'neighbours': found}) + '\n')
            # log progress
            if (index + 1) % 25 == 0:
                log(f'Retrieved public context for {index + 1:,} submissions.')

    # clean up & close database connection (we are not using 'with' block here)
    database.close()

    # Exclude records with too little prior context and persist the inputs used by this run
    enough = prior_counts >= args.min_prior
    if not enough.all():
        log(f'Dropped {(~enough).sum():,} submissions with fewer than {args.min_prior} prior papers.', 'WARNING')
    rows = rows.loc[enough].reset_index(drop = True)  # drop
    # cat the prior count to the dataset table too
    rows['prior_publications'] = prior_counts[enough]
    # filter everything
    query, contexts, mask = query[enough], contexts[enough], mask[enough]
    neighbour_ids, neighbour_dates = neighbour_ids[enough], neighbour_dates[enough]

    # try to create k-folds
    if rows['id'].nunique() < args.folds:
        raise ValueError('Too few eligible manuscripts for the configured fold count.')
    y = rows['Novelty'].to_numpy(dtype = np.float32)
    assignments = make_folds(rows, args.folds, args.repeats, args.seed)
    # record and save the split
    assignments.to_csv(output / 'folds.csv', index = False)
    rows.drop(columns = ['date'], errors = 'ignore').to_csv(output / 'manuscripts.csv', index = False)
    write_json(output / 'run_config.json', {**vars(args), 'encoder': encoder_info,
        'configurations': CONFIGURATIONS, 'protocol': 'Repeated manuscript-grouped stratified folds; fold assignments are saved in folds.csv.',
        'projection': 'PCA and scaling fitted on training submissions and their retrieved papers only.',
        'cutoff': 'Submission year start; retrieval is strict and excludes papers on or after the cutoff.',
        'label': 'Reviewer novelty answer mean; labels and review text are never passed to the encoder.'})
    np.savez_compressed(output / 'retrieved_embeddings.npz', id = rows['id'].to_numpy(dtype = str),
                        query = query, neighbours = contexts, mask = mask,
                        neighbour_id = neighbour_ids.astype(str), publication_date = neighbour_dates.astype(str),
                        Novelty = y)

    # Derive calendar and relative-time inputs with actual ISO dates and fixed year units
    origin = np.datetime64(pd.to_datetime(args.time_origin, format = '%Y-%m-%d', errors = 'raise').date(), 'D')
    cutoffs = pd.to_datetime(rows['reference_date'], format = '%Y-%m-%d', errors = 'raise').to_numpy(dtype = 'datetime64[D]')
    dates = np.broadcast_to(cutoffs[:, None], mask.shape).copy()
    dates[mask] = pd.to_datetime(neighbour_dates[mask], format = '%Y-%m-%d', errors = 'raise').to_numpy(dtype = 'datetime64[D]')
    if np.isnat(dates).any() or np.any(dates[mask] >= np.broadcast_to(cutoffs[:, None], mask.shape)[mask]):
        raise ValueError('Retrieved records must have valid dates strictly before the submission cutoff.')
    times = (np.concatenate([dates, cutoffs[:, None]], axis = 1) - origin).astype(float) / args.days_per_year
    # valid is a 2D boolean array of shape (submissions, top_k + 1) -> indicates which neighbours and the submission itself are valid
    valid = np.concatenate([mask, np.ones((len(rows), 1), dtype = bool)], axis = 1)

    # generate shuffled dates for the shuffled control configurations
    # and save everything to npz file
    shuffled = times.copy()
    permutation = np.tile(np.arange(mask.shape[1]), (len(rows), 1))
    rng = np.random.default_rng(args.seed)
    for index in range(len(rows)):
        positions = np.flatnonzero(mask[index])
        permutation[index, positions] = rng.permutation(positions)
        shuffled[index, positions] = times[index, permutation[index, positions]]
    np.savez_compressed(output / 'temporal_inputs.npz', id = rows['id'].to_numpy(dtype = str), times = times,
                        shuffled_times = shuffled, valid = valid, permutation = permutation,
                        neighbour_id = neighbour_ids.astype(str))


    # [TRAINING] Train all configurations on repeated folds and save out-of-fold predictions
    predictions, losses, parameter_rows = [], [], []
    time_tensor = torch.tensor(times, dtype = torch.float32, device = args.device)
    shuffled_tensor = torch.tensor(shuffled, dtype = torch.float32, device = args.device)
    valid_tensor = torch.tensor(valid, dtype = torch.bool, device = args.device)
    # repeat the whole experiment 
    for repeat in range(args.repeats):
        assigned = assignments.loc[assignments['repeat'] == repeat].set_index('id').loc[rows['id'], 'fold'].to_numpy()
        # repeat for k-fold validation
        for fold in range(args.folds):

            # split the training and test indices for this fold
            train, test = np.flatnonzero(assigned != fold), np.flatnonzero(assigned == fold)
            # sanity check
            if set(rows.iloc[train]['id']) & set(rows.iloc[test]['id']):
                raise ValueError('A manuscript appears in both training and test folds.')
            
            # fit PCA and scaling on the training submissions and their retrieved neighbours
            training_tokens = np.concatenate([query[train], contexts[train][mask[train]]], axis = 0)
            training_tokens = np.unique(training_tokens, axis = 0)
            dimension = min(args.components, len(train) - 1, query.shape[1], len(training_tokens) - 1)
            if dimension < 1:
                raise ValueError('Insufficient training variation for PCA.')
            pca = PCA(n_components = dimension, svd_solver = 'full').fit(training_tokens)
            scaler = StandardScaler().fit(pca.transform(training_tokens))
            projected = np.zeros((len(rows), mask.shape[1] + 1, dimension), dtype = np.float32)
            projected[:, -1] = scaler.transform(pca.transform(query))
            if mask.any():
                projected[:, :-1][mask] = scaler.transform(pca.transform(contexts[mask]))
            tokens = torch.tensor(projected, dtype = torch.float32, device = args.device)
            target_mean, target_scale = float(y[train].mean()), float(y[train].std())
            target_scale = target_scale if target_scale > 0 else 1.0
            target = torch.tensor((y[train] - target_mean) / target_scale, dtype = torch.float32, device = args.device)
            fold_name = f'repeat_{repeat}_fold_{fold}'
            prep = output / 'preprocessing' / fold_name
            prep.mkdir(parents = True)
            # save the prepared inputs for this fold
            np.savez_compressed(prep / 'projection.npz', pca_mean = pca.mean_, pca_components = pca.components_,
                                feature_mean = scaler.mean_, feature_scale = scaler.scale_, target_mean = target_mean,
                                target_scale = target_scale, train_indices = train, test_indices = test)

            # train all configurations for this fold
            for name, switches in CONFIGURATIONS.items():
                # set torch seed (we progressively change the seed for each repeat and fold)
                torch.manual_seed(args.seed + repeat * 1000 + fold)
                # setup the model 'TemporalTransformerRegressor'
                model_config = dict(dimension = dimension, width = args.width, heads = args.heads, layers = args.layers,
                                    dropout = args.dropout, frequencies = args.frequencies, min_period = args.min_period,
                                    max_period = args.max_period, absolute_scale = args.absolute_scale,
                                    learn_frequencies = bool(args.learn_frequencies),
                                    **{key: value for key, value in switches.items() if key != 'shuffle'})
                model = TemporalTransformerRegressor(**model_config).to(args.device)
                # setup optimiser
                optimiser = torch.optim.AdamW(
                    model.parameters(),
                    lr = args.learning_rate,
                    weight_decay = args.weight_decay
                )

                # meta dictionary
                parameter_rows.append({'repeat': repeat, 'fold': fold, 'configuration': name,
                                       'parameters': sum(value.numel() for value in model.parameters())})

                # if shuffled configuration, use shuffled tensor
                date_tensor = shuffled_tensor if switches['shuffle'] else time_tensor

                # start training (set model to training mode)
                model.train()
                for epoch in range(args.epochs):  # for each epoch
                    optimiser.zero_grad()
                    # forward pass and calculate the loss (l2/MSE)
                    loss = torch.nn.functional.mse_loss(model(tokens[train], date_tensor[train], valid_tensor[train]), target)
                    if not torch.isfinite(loss):
                        raise ValueError(f'Non-finite training loss for {name} in {fold_name}.')
                    # backward pass & log
                    loss.backward()
                    optimiser.step()
                    losses.append({'repeat': repeat, 'fold': fold, 'configuration': name, 'epoch': epoch + 1,
                                   'training_mse_standardised': float(loss.detach().cpu())})
                
                # after training, evaluate on the test set (set model to evaluation mode)
                model.eval()
                with torch.inference_mode():
                    # forward pass to get the estimated novelty score
                    estimate = model(tokens[test], date_tensor[test], valid_tensor[test]).cpu().numpy() * target_scale + target_mean
                
                # save the trained model and its configuration for this fold and configuration
                checkpoint = output / name / fold_name
                checkpoint.mkdir(parents = True)
                torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, checkpoint / 'model.pt')
                write_json(checkpoint / 'model_config.json', model_config)
                for index, value in zip(test, estimate):
                    # save prediction and GT as well
                    predictions.append({'id': rows.iloc[index]['id'], 'subset': rows.iloc[index]['subset'],
                                        'repeat': repeat, 'fold': fold, 'configuration': name,
                                        'Novelty': float(y[index]), 'prediction': float(value)})
            
            # after all configurations are trained, also save the mean prediction for this fold
            for index in test:
                predictions.append({'id': rows.iloc[index]['id'], 'subset': rows.iloc[index]['subset'],
                                    'repeat': repeat, 'fold': fold, 'configuration': 'training_mean',
                                    'Novelty': float(y[index]), 'prediction': target_mean})
            log(f'Repeat {repeat + 1}/{args.repeats}, fold {fold + 1}/{args.folds}: all temporal configurations trained.')
    # [TRAINING] End of repeated fold training


    # Save out-of-fold predictions, summaries and a compact comparison plot
    table = pd.DataFrame(predictions)
    table.to_csv(output / 'predictions.csv', index = False)
    loss_table = pd.DataFrame(losses)
    loss_table.to_csv(output / 'training_losses.csv', index = False)
    pd.DataFrame(parameter_rows).to_csv(output / 'parameter_counts.csv', index = False)
    scores = []
    for (repeat, name), part in table.groupby(['repeat', 'configuration']):
        scores.append({'repeat': int(repeat), 'configuration': name, 'group': 'all',
                       **metrics(part['Novelty'].to_numpy(), part['prediction'].to_numpy())})
        for subset, group in part.groupby('subset'):
            scores.append({'repeat': int(repeat), 'configuration': name, 'group': subset,
                           **metrics(group['Novelty'].to_numpy(), group['prediction'].to_numpy())})
    score_table = pd.DataFrame(scores)
    score_table.to_csv(output / 'metrics.csv', index = False)
    score_table.groupby(['group', 'configuration'])[['mae', 'rmse', 'pearson', 'spearman']].agg(['mean', 'std']).to_csv(output / 'metrics_summary.csv')
    pivot = table.pivot(index = ['repeat', 'id', 'Novelty'], columns = 'configuration', values = 'prediction').reset_index()
    pairs = [(name, 'semantic_only') for name in CONFIGURATIONS if name != 'semantic_only']
    pairs += [('relative_time', 'relative_shuffled'), ('absolute_time', 'absolute_shuffled'),
              ('combined_time', 'combined_shuffled')]
    comparisons = []
    for name, control in pairs:
        for _, row in pivot.iterrows():
            comparisons.append({'id': row['id'], 'repeat': row['repeat'], 'configuration': name, 'control': control,
                                'absolute_error_difference': abs(row[name] - row['Novelty']) - abs(row[control] - row['Novelty'])})
    pd.DataFrame(comparisons).to_csv(output / 'paired_errors.csv', index = False)
    fig, axes = plt.subplots(1, 3, figsize = (14, 4), layout = 'constrained')
    for axis, metric in zip(axes, ('mae', 'rmse', 'spearman')):
        for index, name in enumerate(['training_mean', *CONFIGURATIONS]):
            values = score_table.loc[score_table['configuration'].eq(name) & score_table['group'].eq('all'), metric].dropna()
            axis.scatter(np.full(len(values), index), values)
        axis.set_xticks(range(len(CONFIGURATIONS) + 1), ['mean', *CONFIGURATIONS], rotation = 60, ha = 'right')
        axis.set_ylabel(metric.upper() if metric != 'spearman' else 'Spearman')
    fig.savefig(output / 'comparison.png', dpi = 180)
    plt.close(fig)
    note = ('Repeated folds describe partition sensitivity, not independent confidence intervals. The submission-year start is an approximate cutoff. '
            'Shuffled controls preserve each submission age set while breaking neighbour-date alignment. The time-only arm still uses semantic retrieval. '
            'PCA and scaling use training submissions and retrieved public embeddings only. No settings are selected using held-out scores.\n')
    (output / 'summary.txt').write_text(score_table.groupby(['group', 'configuration'])[['mae', 'rmse', 'pearson', 'spearman']].mean().to_string() + '\n\n' + note)
    (output / 'INCOMPLETE').unlink()
    write_json(output / 'COMPLETE.json', {'records': len(rows), 'folds': args.folds, 'repeats': args.repeats,
                                          'elapsed_seconds': time.monotonic() - started, **memory_report()})
    log(f'Temporal comparison complete: {output}', 'OK')

    # the returned stuff is output path
    return output


# [Main] Parse remote input files and configurable fold/network settings
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description = 'REMOTE pipeline - embedding predictor with temporal embeddings'
    )
    parser.add_argument('--config', type = Path, default = Path(CONFIG_PATH))

    # Combined manuscript metadata, text and reviewer responses.
    parser.add_argument('--submissions', type = Path, required = True)

    parser.add_argument('--results-root', type = Path, default = RESULTS_ROOT)
    parser.add_argument('--top-k', type = int, default = TOP_K)
    parser.add_argument('--min-prior', type = int, default = MIN_PRIOR)
    parser.add_argument('--chunk-size', type = int, default = CHUNK_SIZE)
    parser.add_argument('--folds', type = int, default = FOLDS)
    parser.add_argument('--repeats', type = int, default = REPEATS)
    parser.add_argument('--seed', type = int, default = SEED)
    parser.add_argument('--components', type = int, default = COMPONENTS)
    parser.add_argument('--width', type = int, default = WIDTH)
    parser.add_argument('--heads', type = int, default = HEADS)
    parser.add_argument('--layers', type = int, default = LAYERS)
    parser.add_argument('--dropout', type = float, default = DROPOUT)
    parser.add_argument('--time-origin', default = TIME_ORIGIN)
    parser.add_argument('--days-per-year', type = float, default = DAYS_PER_YEAR)
    parser.add_argument('--absolute-scale', type = float, default = ABSOLUTE_SCALE)
    parser.add_argument('--frequencies', type = int, default = FREQUENCIES)
    parser.add_argument('--min-period', type = float, default = MIN_PERIOD)
    parser.add_argument('--max-period', type = float, default = MAX_PERIOD)
    parser.add_argument('--learn-frequencies', type = int, choices = (0, 1), default = int(LEARN_FREQUENCIES))
    parser.add_argument('--epochs', type = int, default = EPOCHS)
    parser.add_argument('--learning-rate', type = float, default = LEARNING_RATE)
    parser.add_argument('--weight-decay', type = float, default = WEIGHT_DECAY)
    parser.add_argument('--memory-gib', type = float, default = MEMORY_GIB)
    parser.add_argument('--device', default = DEVICE)

    # HF / transformers model cache directory
    parser.add_argument('--cache', type = Path, default = CACHE_PATH)

    run(parser.parse_args())

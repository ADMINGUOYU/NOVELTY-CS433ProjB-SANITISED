# file: remote_pipeline.py
# Encode private submissions and run the v3 similarity and regression analyses
# run with `python -m models.v3_emb_predictor.remote_pipeline`

# for type hinting
from __future__ import annotations

# [SETUP] ====================================
# Retrieval and similarity analysis
MIN_PRIOR = 50
BATCH_SIZE = 4
CHUNK_SIZE = 256
TOP_KS = [1, 3, 5, 10, 15, 20, 30, 50, 100, 200, 1000]
TOP_SHARES = [0.001, 0.01, 0.05]
FIXED_POOL = 3000
FIXED_DRAWS = 3
K_TIME = 10

# Time and citation measures
DECAYS = {'none': None, 'lin10': ['linear', 10], 'lin20': ['linear', 20], 'exp2': ['exp', 2], 'exp5': ['exp', 5], 'exp10': ['exp', 10], 'exp20': ['exp', 20], 'biexp2_20': ['biexp', [2, 20]], 'win5': ['window', 5], 'win10': ['window', 10]}
WINDOW_YEARS = [3, 5, 10, 15]
SPLIT_YEARS = [3, 5]
FAME_SPEED_DECAY = 'exp5'
FAME_SPEED_FACTOR = 3.0
EVERGREEN = ['exp5', 'exp10']
FAME_TOP_SHARE = 0.1
FAME_SHARE_SWEEP = [0.01, 0.05, 0.25]
FAME_MIN_AGE = 3

# Optional earlier-submission and text-only analyses
RUN_STEP_7 = 1
RUN_STEP_8 = 1
SUB_WINDOWS = [1, 2, 3]
SUB_MIN_POOL = 50
DUPLICATE_SIMILARITY = 0.95
RIDGE_STRENGTHS = [0.01, 0.1, 1.0, 10.0, 100.0]
FORWARD_MIN_YEARS = 3
BENCHMARK_MIN_ROWS = 200
JOINT_MIN_ROWS_PER_PARAMETER = 10
RESIDUAL_MEASURES = ['top10_mean', 'win5y_top10_mean', 'recent5y_sim', 'sub2y_top10_mean']

# Manuscript-grouped evaluation
FOLDS = 5
REPEATS = 1
SEED = 433

# Device, output and cache settings
DEVICE = 'cpu'
MEMORY_GIB = 2.0
RESULTS_ROOT = './results'
CONFIG = './run_config.json'
CACHE = './data/cache'

# ============================================

# import libraries
import argparse
import gc
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from dataset.submissions.dataset import SubmissionDataset
from models.v3_emb_predictor.modules.encoder import Encoder
from models.v3_emb_predictor.modules.measures import score_year, score_submission_pool
from models.v3_emb_predictor.modules.evaluation import evaluate
from models.v3_emb_predictor.runtime import create_run, write_json, limit_memory, memory_report
from utility.database import Database
from utility.logging import log
from utility.packer import verify_manifest


# [Function] Run private encoding, similarity analysis and grouped evaluation in sequence
def run(args: argparse.Namespace) -> Path:

    # [SETUP] Validate remote choices before touching private data or allocating models.
    root = Path(__file__).resolve().parents[2]
    positive = (args.min_prior, args.batch_size, args.chunk_size, args.fixed_pool, args.fixed_draws,
                args.k_time, args.sub_min_pool, args.repeats, args.benchmark_min_rows,
                args.joint_min_rows_per_parameter)
    if min(positive) < 1 or args.folds < 2 or args.seed < 0 or args.forward_min_years < 2:
        raise ValueError('Invalid batching, retrieval or evaluation settings.')
    if not args.top_ks or not all(type(k) is int and k > 0 for k in args.top_ks) or args.k_time not in args.top_ks:
        raise ValueError('Positive top-k values must include K_TIME.')
    if not args.split_years or not args.window_years or not args.sub_windows:
        raise ValueError('Time-window lists must not be empty.')
    if min([*args.split_years, *args.window_years, *args.sub_windows]) <= 0:
        raise ValueError('Time windows must be positive.')
    shares = [*args.top_shares, args.fame_top_share, *args.fame_share_sweep]
    if not all(np.isfinite(value) and 0 < value <= 1 for value in shares):
        raise ValueError('Pool and fame shares must be in (0, 1].')
    if not args.ridge_strengths or not all(np.isfinite(value) and value > 0 for value in args.ridge_strengths):
        raise ValueError('Ridge strengths must be finite and positive.')
    if not 0 < args.duplicate_similarity <= 1 or args.fame_min_age < 0 or not np.isfinite(args.fame_speed_factor) or args.fame_speed_factor < 0:
        raise ValueError('Invalid duplicate or citation settings.')
    if not isinstance(args.decays, dict) or not args.evergreen:
        raise ValueError('Decay rules must be a mapping and EVERGREEN must not be empty.')
    for spec in args.decays.values():
        if spec is not None:
            kind, years = spec
            values = years if kind == 'biexp' else [years]
            if kind not in ('linear', 'window', 'exp', 'biexp') or not all(np.isfinite(value) and value > 0 for value in values):
                raise ValueError('Invalid decay rule.')
            if kind == 'biexp' and len(values) != 2:
                raise ValueError('Biexponential decay requires two half-lives.')
    if not set([args.fame_speed_decay, *args.evergreen]).issubset(args.decays):
        raise ValueError('Fame modifiers reference an undefined decay.')
    if args.decays[args.fame_speed_decay] is None or args.decays[args.fame_speed_decay][0] != 'exp':
        raise ValueError('Fame-speed decay must specify an exponential half-life.')
    limit_memory(args.memory_gib)
    if not (root / 'COMPLETE.json').is_file():
        raise ValueError('Run the remote pipeline from a completed packed v3 bundle.')
    if (root / 'bundle_manifest.json').is_file():
        verify_manifest(root)
    config = json.loads(args.config.read_text())
    output = create_run(args.results_root, 'remote')
    started = time.monotonic()
    write_json(output / 'run_config.json', {**vars(args), 'shared_assets': config,
        'dating': 'Exact submission dates; year-start cut-off only for v2 baselines and fixed random pools.',
        'targets': 'Reviewer answers and submission metadata Novelty are analysed separately.',
        'future_control': 'subnext2y is diagnostic only, never a joint or ridge predictor.',
        'within_year_benchmark': 'Means fitted on the inner/outer training rows only.',
        'interaction': 'Uncentred similarity times age with both main effects; equivalent OLS design span to centred interaction.'})

    # [PRIVATE DATA] Read each manuscript once from the combined table.
    # Repeated reviewer rows must carry identical manuscript fields.
    rows = pd.DataFrame(list(SubmissionDataset(args.submissions)))
    required = {'id', 'Date', 'title', 'abstract', 'Novelty'}
    if rows.empty or not required.issubset(rows):
        raise ValueError('Submissions require text, dates and metadata Novelty.')
    rows['id'] = rows['id'].astype(str)
    rows['date'] = pd.to_datetime(rows['Date'], format = 'mixed', utc = True, errors = 'coerce').dt.tz_convert(None)
    usable = rows['date'].notna() & rows['title'].fillna('').str.strip().ne('')
    rows.loc[~usable, ['id', 'Date']].to_csv(output / 'excluded_submissions.csv', index = False)
    rows = rows.loc[usable].reset_index(drop = True)
    if rows.empty or not rows['id'].is_unique:
        raise ValueError('No usable submissions or duplicate manuscript IDs.')
    rows['sub_year'] = rows['date'].dt.year
    rows['Novelty'] = pd.to_numeric(rows['Novelty'], errors = 'coerce')
    rows.loc[~rows['Novelty'].between(1, 5), 'Novelty'] = np.nan
    reviews = pd.DataFrame(SubmissionDataset(args.submissions).reviews(), columns = ['Id', 'Reviewer', 'Novelty'])
    reviews = reviews.dropna(subset = ['Novelty']).rename(columns = {'Id': 'id'})

    # [ENCODING] Use the packed encoder for submissions in bounded batches.
    info = config['encoder']
    encoder = Encoder(info['name'], root / info.get('snapshot', info.get('assets')),
                      device = args.device, cache = root / args.cache / 'hub')
    embeddings = np.lib.format.open_memmap(output / 'submission_embeddings.npy', mode = 'w+',
                                          dtype = np.float32, shape = (len(rows), encoder.dimension))
    for start in range(0, len(rows), args.batch_size):
        records = rows.iloc[start:start + args.batch_size][['title', 'abstract']].to_dict('records')
        embeddings[start:start + len(records)] = encoder.encode(records)
    embeddings.flush()
    dimension = encoder.dimension
    del encoder
    gc.collect()
    rows.drop(columns = ['Title', 'Abstract', 'title', 'abstract'], errors = 'ignore').to_csv(output / 'manuscripts.csv', index = False)
    # Text is no longer needed by the statistical analysis.
    rows = rows[['id', 'date', 'sub_year', 'Novelty']].copy()
    log(f'Encoded {len(rows):,} private submissions with {info["name"]}.')

    # [PUBLIC DICTIONARY] Stream SQLite vectors into disk-backed, date-sorted matrices.
    # SQL exports all rows here because v3 needs whole-pool statistics, not just top-k hits.
    with Database(root / config['database'], readonly = True, chunk_size = args.chunk_size) as database:
        if database.get_metadata('public_only') is not True or database.get_metadata('encoder') != info:
            raise ValueError('Dictionary provenance does not match the packed encoder.')
        if dimension != database.get_metadata('primary_dimension') or not len(database):
            raise ValueError('Empty dictionary or incompatible embedding dimension.')
        count = len(database)
        cosine = np.lib.format.open_memmap(output / 'public_cosine.npy', mode = 'w+', dtype = np.float32, shape = (count, dimension))
        pearson = np.lib.format.open_memmap(output / 'public_pearson.npy', mode = 'w+', dtype = np.float32, shape = (count, dimension))
        pub_ids, dates = [], []
        cursor = database.connection.execute('SELECT id, publication_date, primary_vector FROM entries ORDER BY publication_date, id')
        offset = 0
        while batch := cursor.fetchmany(args.chunk_size):
            vectors = np.stack([np.frombuffer(record[2], dtype = '<f4') for record in batch])
            cosine[offset:offset + len(batch)] = vectors / np.linalg.norm(vectors, axis = 1, keepdims = True)
            vectors -= vectors.mean(axis = 1, keepdims = True)
            norms = np.linalg.norm(vectors, axis = 1, keepdims = True)
            pearson[offset:offset + len(batch)] = np.divide(vectors, norms, out = np.full_like(vectors, np.nan), where = norms > 0)
            pub_ids.extend(record[0] for record in batch)
            dates.extend(record[1] for record in batch)
            offset += len(batch)
        cosine.flush()
        pearson.flush()
    pub_dates = np.asarray(dates, dtype = 'datetime64[D]')
    pub_year = pub_dates.astype('datetime64[Y]').astype(int) + 1970
    pd.DataFrame({'openalex_id': pub_ids, 'publication_date': dates}).to_csv(output / 'public_index.csv', index = False)

    # [CITATIONS] Optional cumulative counts as of each year-end, keyed by OpenAlex ID.
    citations, citation_report = {}, []
    for label in ('field', 'all'):
        relative = config.get('citations', {}).get(label)
        if not relative:
            citation_report.append(dict(source = label, status = 'not supplied'))
            log(f'No {label} citation snapshot; related fame measures will be omitted.')
            continue
        table = pd.read_csv(root / relative, dtype = {'openalex_id': str}).set_index('openalex_id')
        if not table.index.is_unique or table.empty or not len(table.columns):
            raise ValueError('Citation tables require unique OpenAlex IDs and year columns.')
        table.columns = table.columns.astype(int)
        if not table.columns.is_unique:
            raise ValueError('Citation snapshot years must be unique.')
        table = table.sort_index(axis = 1).apply(pd.to_numeric, errors = 'raise')
        if not np.isfinite(table.to_numpy()).all() or (table.to_numpy() < 0).any():
            raise ValueError('Citation snapshots must contain finite non-negative cumulative counts.')
        citations[label] = table.reindex(pub_ids).fillna(0)
        citation_report.append(dict(source = label, status = 'loaded', matched = int(table.index.isin(pub_ids).sum())))
    pd.DataFrame(citation_report).to_csv(output / 'citation_report.csv', index = False)

    # [STEPS 0-5] Score each year against date-eligible papers using the original measure definitions.
    rng = np.random.default_rng(args.seed)
    year_results = []
    for year in sorted(rows['sub_year'].unique()):
        selected = np.flatnonzero(rows['sub_year'].eq(year))
        jan1 = int(np.searchsorted(pub_dates, np.datetime64(f'{year}-01-01')))
        end = int(np.searchsorted(pub_dates, np.datetime64(f'{year + 1}-01-01')))
        if jan1 < args.min_prior:
            log(f'{year}: fewer than {args.min_prior} prior papers at year start; public measures unavailable.', 'WARNING')
            result = pd.DataFrame(index = range(len(selected)))
        else:
            famous = {}
            for label, table in citations.items():
                # Use the latest snapshot no later than the previous year, never a future count.
                available = table.columns[table.columns <= year - 1]
                counts = table[available.max()].to_numpy()[:end] if len(available) else np.zeros(end)
                cohort = pd.Series(counts).groupby(pub_year[:end])
                old_enough = pub_year[:end] <= year - args.fame_min_age
                flags = {}
                for share in [args.fame_top_share, *args.fame_share_sweep]:
                    threshold = cohort.transform(lambda values: values.quantile(1 - share)).to_numpy()
                    flags[share] = (counts >= threshold) & (counts > 0) & old_enough
                famous[label] = (flags, cohort.rank(pct = True).to_numpy())
            result = score_year(np.asarray(embeddings[selected]), rows.iloc[selected]['date'].to_numpy(dtype = 'datetime64[D]'),
                                cosine[:end], pearson[:end], pub_dates[:end], jan1, rng, famous, args)
        result.insert(0, 'sub_year', year)
        result.insert(0, 'id', rows.iloc[selected]['id'].to_numpy())
        year_results.append(result)
        log(f'{year}: scored {len(selected):,} submissions; {jan1:,} papers before year start.')
    scores = pd.concat(year_results, ignore_index = True)
    # Use raw products with both main effects; no held-out sample statistics enter this feature.
    if f'top{args.k_time}_mean' in scores:
        scores['top_x_age'] = scores[f'top{args.k_time}_mean'] * scores[f'nn_age_top{args.k_time}']
    del cosine, pearson
    # These matrices were scratch buffers; the persistent dictionary and index reproduce them.
    for name in ('public_cosine.npy', 'public_pearson.npy'):
        (output / name).unlink()

    # [STEP 7] Earlier-submission pools use every usable dated submission, irrespective of its label.
    normalised = np.asarray(embeddings).copy()
    normalised /= np.linalg.norm(normalised, axis = 1, keepdims = True)
    if args.run_step_7:
        pool, duplicates = score_submission_pool(rows['id'].to_numpy(), normalised,
                                                 rows['date'].to_numpy(dtype = 'datetime64[s]'), args)
        scores = scores.merge(pool, on = 'id', validate = 'one_to_one')
        log(f'{duplicates:,} submissions have duplicate-like earlier pairs excluded from pool measures.')
    scores.to_csv(output / 'novelty_scores_v3.csv', index = False)
    reviewer = reviews.merge(scores, on = 'id', how = 'inner', validate = 'many_to_one')
    submission = rows[['id', 'Novelty']].merge(scores, on = 'id', validate = 'one_to_one')
    frames = {'reviewer': reviewer, 'submission': submission}

    # [EVALUATION] One manuscript assignment per repeat, reused for all measures and reviewer rows.
    labelled = np.sort(pd.concat([reviewer[['id', 'Novelty']], submission[['id', 'Novelty']]]).dropna()['id'].unique())
    if len(labelled) < args.folds:
        raise ValueError('Too few labelled manuscripts for the configured fold count.')
    assignments = []
    for repeat in range(args.repeats):
        fold = np.random.default_rng(args.seed + repeat).permutation(len(labelled)) % args.folds
        assignments.extend(dict(id = identifier, repeat = repeat, fold = int(value)) for identifier, value in zip(labelled, fold))
    assignments = pd.DataFrame(assignments)
    assignments.to_csv(output / 'folds.csv', index = False)
    evaluate(frames, normalised, rows['id'].to_numpy(), assignments, args, output)

    # [PLOT] Descriptive correlations; signed axes avoid presenting familiarity as novelty.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    table = pd.read_csv(output / 'results_v3_single.csv')
    available = [name for name in [f'top{args.k_time}_mean', 'all_mean', f'win5y_top{args.k_time}_mean',
                                   'fam_exp5', f'nn_age_top{args.k_time}', f'sub2y_top{args.k_time}_mean'] if name in table['measure'].values]
    fig, axes = plt.subplots(1, 2, figsize = (12, 5), layout = 'constrained')
    for axis, level in zip(axes, frames):
        part = table.loc[table['level'].eq(level)].set_index('measure').reindex(available)
        positions = np.arange(len(part))
        axis.barh(positions - 0.18, part['r'], height = 0.35, label = 'Overall')
        axis.barh(positions + 0.18, part['r_within_year'], height = 0.35, label = 'Within year')
        axis.set_yticks(positions, available)
        axis.set(title = level, xlabel = 'Pearson correlation with novelty rating', xlim = (-1, 1))
        axis.axvline(0, color = 'grey', linewidth = 0.8)
        axis.legend()
    fig.savefig(output / 'measure_correlations.png', dpi = 180)
    plt.close(fig)
    (output / 'summary.txt').write_text(
        'Similarity measures describe familiarity; their correlation sign is retained. Correlation squared is descriptive, not held-out predictive R-squared.\n'
        'Joint and ridge CV keep manuscript IDs together. Within-year ridge centring uses training data only. Reviewer rows are not independent manuscripts.\n'
        'Earlier-submission pools use only earlier text, without labels. The future-submission control is diagnostic only. Near-duplicate pairs are excluded, not merged.\n'
        'Citation files must supply cumulative counts at each year-end. Missing citation sources are recorded. Repeated folds measure split sensitivity.\n'
        'ICC is an agreement estimate under its assumptions, not a guaranteed prediction ceiling. Residual correlations are exploratory, not validated incremental predictive R-squared.\n')
    write_json(output / 'COMPLETE.json', {'submissions': len(rows), 'folds': args.folds, 'repeats': args.repeats,
                                         'elapsed_seconds': time.monotonic() - started, **memory_report()})
    (output / 'INCOMPLETE').unlink()
    log(f'V3 analysis complete: {output}', 'OK')
    return output


# [Main] All experiment choices belong to this remote process
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'REMOTE pipeline - v3 embedding similarity analysis')
    parser.add_argument('--submissions', type = Path, required = True)
    # Retrieval and similarity analysis
    parser.add_argument('--min-prior', type = int, default = MIN_PRIOR)
    parser.add_argument('--batch-size', type = int, default = BATCH_SIZE)
    parser.add_argument('--chunk-size', type = int, default = CHUNK_SIZE)
    parser.add_argument('--top-ks', type = json.loads, default = TOP_KS)
    parser.add_argument('--top-shares', type = json.loads, default = TOP_SHARES)
    parser.add_argument('--fixed-pool', type = int, default = FIXED_POOL)
    parser.add_argument('--fixed-draws', type = int, default = FIXED_DRAWS)
    parser.add_argument('--k-time', type = int, default = K_TIME)
    # Time and citation measures
    parser.add_argument('--decays', type = json.loads, default = DECAYS)
    parser.add_argument('--window-years', type = json.loads, default = WINDOW_YEARS)
    parser.add_argument('--split-years', type = json.loads, default = SPLIT_YEARS)
    parser.add_argument('--fame-speed-decay', type = str, default = FAME_SPEED_DECAY)
    parser.add_argument('--fame-speed-factor', type = float, default = FAME_SPEED_FACTOR)
    parser.add_argument('--evergreen', type = json.loads, default = EVERGREEN)
    parser.add_argument('--fame-top-share', type = float, default = FAME_TOP_SHARE)
    parser.add_argument('--fame-share-sweep', type = json.loads, default = FAME_SHARE_SWEEP)
    parser.add_argument('--fame-min-age', type = int, default = FAME_MIN_AGE)
    # Optional earlier-submission and text-only analyses
    parser.add_argument('--run-step-7', type = int, default = RUN_STEP_7, choices = (0, 1))
    parser.add_argument('--run-step-8', type = int, default = RUN_STEP_8, choices = (0, 1))
    parser.add_argument('--sub-windows', type = json.loads, default = SUB_WINDOWS)
    parser.add_argument('--sub-min-pool', type = int, default = SUB_MIN_POOL)
    parser.add_argument('--duplicate-similarity', type = float, default = DUPLICATE_SIMILARITY)
    parser.add_argument('--ridge-strengths', type = json.loads, default = RIDGE_STRENGTHS)
    parser.add_argument('--forward-min-years', type = int, default = FORWARD_MIN_YEARS)
    parser.add_argument('--benchmark-min-rows', type = int, default = BENCHMARK_MIN_ROWS)
    parser.add_argument('--joint-min-rows-per-parameter', type = int, default = JOINT_MIN_ROWS_PER_PARAMETER)
    parser.add_argument('--residual-measures', type = json.loads, default = RESIDUAL_MEASURES)
    # Manuscript-grouped evaluation
    parser.add_argument('--folds', type = int, default = FOLDS)
    parser.add_argument('--repeats', type = int, default = REPEATS)
    parser.add_argument('--seed', type = int, default = SEED)
    # Device, output and cache settings
    parser.add_argument('--device', type = str, default = DEVICE)
    parser.add_argument('--memory-gib', type = float, default = MEMORY_GIB)
    parser.add_argument('--results-root', type = Path, default = RESULTS_ROOT)
    parser.add_argument('--config', type = Path, default = CONFIG)
    parser.add_argument('--cache', type = Path, default = CACHE)
    run(parser.parse_args())

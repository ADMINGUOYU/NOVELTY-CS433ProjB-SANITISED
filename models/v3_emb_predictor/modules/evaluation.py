# file: evaluation.py
# Reviewer/submission correlations, grouped regressions and text-only benchmarks

# for type hinting
from __future__ import annotations

# import libraries
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from utility.logging import log


# [Function] Fit several ridge strengths with one centred eigendecomposition
def ridge_predictions(x: np.ndarray, y: np.ndarray, test: np.ndarray, strengths: list[float]) -> np.ndarray:
    mean_x, mean_y = x.mean(axis = 0), y.mean()
    centred = x - mean_x
    gram = centred.T @ centred
    values, vectors = np.linalg.eigh(gram)
    values = np.maximum(values, 0.0)
    # Match the source: regularisation is relative to the mean Gram eigenvalue.
    unit = max(values.sum() / x.shape[1], 1e-12)
    rhs = vectors.T @ (centred.T @ (y - mean_y))
    coefficients = vectors @ (rhs[:, None] / (values[:, None] + unit * np.asarray(strengths)))
    return (test - mean_x) @ coefficients + mean_y


# [Function] Run the analysis tables sequentially on shared manuscript folds
def evaluate(frames: dict[str, pd.DataFrame], embeddings: np.ndarray, ids: np.ndarray,
             assignments: pd.DataFrame, args: argparse.Namespace, output: Path) -> None:

    # [SINGLE MEASURES] Signed correlations and descriptive within-year correlations.
    single = []
    identity = {'id', 'sub_year', 'Novelty', 'Reviewer'}
    for level, frame in frames.items():
        for measure in [name for name in frame if name not in identity]:
            data = frame[['sub_year', 'Novelty', measure]].replace([np.inf, -np.inf], np.nan).dropna()
            x, y = data[measure], data['Novelty']
            correlation = x.corr(y) if len(data) >= 3 and x.std() > 0 and y.std() > 0 else np.nan
            centred = data[[measure, 'Novelty']] - data.groupby('sub_year')[[measure, 'Novelty']].transform('mean')
            within = centred[measure].corr(centred['Novelty']) if len(data) >= 3 and (centred.std() > 0).all() else np.nan
            step = ('0 check (v2)' if measure.startswith(('cosine_', 'pearson_')) else
                    '7 submission pool' if measure.startswith(('sub', 'n_sub')) else
                    '4 fame' if any(word in measure for word in ('fame', 'famous', 'evergreen')) else
                    '3 time' if measure.startswith(('fam_', 'win')) else
                    '5 recent or older' if measure.startswith(('recent', 'older', 'nn_age', 'top_x_age')) else
                    '2 pool size' if 'pct' in measure or measure.startswith('fixed') or measure == 'n_prior' else '1 top-k')
            single.append(dict(step = step, measure = measure, level = level, n = len(data), r = correlation,
                               R2 = correlation ** 2, r_within_year = within, R2_within_year = within ** 2,
                               diagnostic_only = measure.startswith('subnext')))
    single_table = pd.DataFrame(single, columns = ['step', 'measure', 'level', 'n', 'r', 'R2', 'r_within_year', 'R2_within_year', 'diagnostic_only'])
    single_table.to_csv(output / 'results_v3_single.csv', index = False)
    log('Single-measure correlations saved; squared correlations are descriptive, not predictive R-squared.')

    # [JOINT MODELS] Ordinary least squares; keep every review of a manuscript in one fold.
    closest, age = f'top{args.k_time}_mean', f'nn_age_top{args.k_time}'
    models = {
        'closest': [closest], 'closest + all papers': [closest, 'all_mean'],
        'closest + age': [closest, age], 'closest + age + interaction': [closest, age, 'top_x_age'],
        'closest + fame (field)': [closest, 'nn_famous_share_field'],
        'closest + fame (all)': [closest, 'nn_famous_share_all'],
    }
    for years in args.split_years:
        models[f'recent + older, {years}-year split'] = [f'recent{years}y_sim', f'older{years}y_sim']
    split = args.split_years[-1]
    combined = [closest, 'all_mean', f'recent{split}y_sim', f'older{split}y_sim', age, 'top_x_age']
    models['all together'] = combined
    models['closest published + submitted'] = [closest, f'sub2y_top{args.k_time}_mean']
    models['all together + submitted'] = combined + [f'sub2y_top{args.k_time}_mean']
    joint, predictions, skipped = [], [], []
    for level, frame in frames.items():
        for name, columns in models.items():
            if not set(columns).issubset(frame):
                skipped.append(dict(stage = 'joint', level = level, model = name, reason = 'Unavailable measures'))
                continue
            data = frame[['id', 'sub_year', 'Novelty', *columns]].replace([np.inf, -np.inf], np.nan).dropna()
            n, p = len(data), len(columns)
            if n < args.joint_min_rows_per_parameter * (p + 1) or data['id'].nunique() < args.folds:
                skipped.append(dict(stage = 'joint', level = level, model = name, reason = 'Too few complete manuscripts/rows'))
                continue
            x, y = data[columns].to_numpy(float), data['Novelty'].to_numpy(float)
            design = np.column_stack([np.ones(n), x])
            beta = np.linalg.lstsq(design, y, rcond = None)[0]
            total = np.square(y - y.mean()).sum()
            r2 = 1 - np.square(y - design @ beta).sum() / total if total > 0 else np.nan
            # Standardised coefficients are descriptive; zero-variance features remain zero.
            scale = x.std(axis = 0)
            xz = (x - x.mean(axis = 0)) / np.where(scale > 0, scale, 1.0)
            yz = (y - y.mean()) / (y.std() or 1.0)
            standardised = np.linalg.lstsq(np.column_stack([np.ones(n), xz]), yz, rcond = None)[0][1:]
            centred = data[columns + ['Novelty']] - data.groupby('sub_year')[columns + ['Novelty']].transform('mean')
            xw = np.column_stack([np.ones(n), centred[columns].to_numpy()])
            yw = centred['Novelty'].to_numpy()
            denominator = np.square(yw).sum()
            within = 1 - np.square(yw - xw @ np.linalg.lstsq(xw, yw, rcond = None)[0]).sum() / denominator if denominator > 0 else np.nan
            for repeat in range(args.repeats):
                lookup = assignments.loc[assignments['repeat'].eq(repeat)].set_index('id')['fold']
                folds = data['id'].map(lookup).to_numpy()
                sse, sst = 0.0, 0.0
                for fold in range(args.folds):
                    train, test = folds != fold, folds == fold
                    if not train.any() or not test.any():
                        continue
                    fitted = np.linalg.lstsq(design[train], y[train], rcond = None)[0]
                    estimate = design[test] @ fitted
                    baseline = y[train].mean()
                    sse += np.square(y[test] - estimate).sum()
                    sst += np.square(y[test] - baseline).sum()
                    predictions.extend(dict(stage = 'joint', model = name, level = level, repeat = repeat,
                                             fold = fold, id = identifier, actual = actual, prediction = value,
                                             baseline = baseline)
                                       for identifier, actual, value in zip(data.loc[test, 'id'], y[test], estimate))
                joint.append(dict(model = name, level = level, repeat = repeat, n = n, R2 = r2,
                                  adj_R2 = 1 - (1 - r2) * (n - 1) / (n - p - 1),
                                  cv_R2 = 1 - sse / sst if sst > 0 else np.nan, R2_within_year = within,
                                  standardised_betas = '; '.join(f'{col} = {value:+.3f}' for col, value in zip(columns, standardised))))
    pd.DataFrame(joint, columns = ['model', 'level', 'repeat', 'n', 'R2', 'adj_R2', 'cv_R2', 'R2_within_year', 'standardised_betas']).to_csv(output / 'results_v3_joint.csv', index = False)

    # [AGREEMENT] One-way random-effects ICC; report unavailable cases explicitly.
    groups = frames['reviewer'].dropna(subset = ['Novelty']).groupby('id')['Novelty']
    sizes, means = groups.size().to_numpy(float), groups.mean().to_numpy()
    count, manuscripts = sizes.sum(), len(sizes)
    agreement = dict(ratings = int(count), manuscripts = manuscripts, mean_ratings = count / manuscripts if manuscripts else None,
                     icc_single = None, icc_mean = None)
    if manuscripts > 1 and count > manuscripts:
        grand = (sizes * means).sum() / count
        between = (sizes * np.square(means - grand)).sum() / (manuscripts - 1)
        within = groups.apply(lambda values: np.square(values - values.mean()).sum()).sum() / (count - manuscripts)
        effective = (count - np.square(sizes).sum() / count) / (manuscripts - 1)
        denominator = between + (effective - 1) * within
        agreement.update(icc_single = (between - within) / denominator if denominator else None,
                         icc_mean = (between - within) / between if between else None)
    pd.DataFrame([agreement]).to_csv(output / 'reviewer_agreement.csv', index = False)

    # [TEXT BENCHMARK] Nested strength selection; train-only within-year centring.
    benchmark, residuals, selection = [], [], []
    position = pd.Index(ids)
    if args.run_step_8:
        for level, frame in frames.items():
            data = frame.dropna(subset = ['Novelty', 'sub_year']).copy()
            data['row'] = position.get_indexer(data['id'])
            data = data.loc[data['row'].ge(0)].reset_index(drop = True)
            if len(data) < args.benchmark_min_rows or data['id'].nunique() < args.folds:
                skipped.append(dict(stage = 'benchmark', level = level, model = 'all', reason = 'Too few labelled manuscripts/rows'))
                continue
            x = np.asarray(embeddings[data['row']], dtype = np.float64)
            y, years = data['Novelty'].to_numpy(float), data['sub_year'].to_numpy(int)
            for repeat in range(args.repeats):
                lookup = assignments.loc[assignments['repeat'].eq(repeat)].set_index('id')['fold']
                folds = data['id'].map(lookup).to_numpy()
                for protocol in ('random folds', 'random folds, within year', 'forward in time'):
                    # Forward testing is deterministic and is not duplicated across repeats.
                    if protocol == 'forward in time' and repeat:
                        continue
                    blocks = np.sort(np.unique(years)) if protocol == 'forward in time' else np.arange(args.folds)
                    estimates, baselines, actuals = [np.full(len(y), np.nan) for _ in range(3)]
                    for index, block in enumerate(blocks):
                        if protocol == 'forward in time':
                            if index < args.forward_min_years:
                                continue
                            train, test = years < block, years == block
                            validation = train & (years == blocks[index - 1])
                        else:
                            train, test = folds != block, folds == block
                            validation = train & (folds == (block + 1) % args.folds)
                        if not test.any() or not train.any():
                            continue
                        inner = train & ~validation
                        strength_index = len(args.ridge_strengths) // 2
                        # Inner and outer preprocessing each use only their own training rows.
                        for stage in ('select', 'fit'):
                            fit = inner if stage == 'select' else train
                            check = validation if stage == 'select' else test
                            if not fit.any() or not check.any():
                                continue
                            xx, yy = x.copy(), y.copy()
                            if protocol == 'random folds, within year':
                                global_x, global_y = x[fit].mean(axis = 0), y[fit].mean()
                                for year in np.unique(years):
                                    within = fit & (years == year)
                                    mean_x = x[within].mean(axis = 0) if within.any() else global_x
                                    mean_y = y[within].mean() if within.any() else global_y
                                    xx[years == year] -= mean_x
                                    yy[years == year] -= mean_y
                            strengths = args.ridge_strengths if stage == 'select' else [args.ridge_strengths[strength_index]]
                            estimate = ridge_predictions(xx[fit], yy[fit], xx[check], strengths)
                            if stage == 'select':
                                strength_index = int(np.square(estimate - yy[check, None]).sum(axis = 0).argmin())
                            else:
                                estimates[check], baselines[check], actuals[check] = estimate[:, 0], yy[fit].mean(), yy[check]
                        selection.append(dict(level = level, repeat = repeat, test = protocol, block = int(block),
                                              strength = args.ridge_strengths[strength_index]))
                    valid = np.isfinite(estimates)
                    total = np.square(actuals[valid] - baselines[valid]).sum()
                    benchmark.append(dict(test = protocol, level = level, repeat = repeat, n = int(valid.sum()),
                                          R2_out_of_sample = 1 - np.square(actuals[valid] - estimates[valid]).sum() / total if total > 0 else np.nan))
                    predictions.extend(dict(stage = 'benchmark', model = protocol, level = level, repeat = repeat,
                                             id = identifier, actual = actual, prediction = estimate, baseline = base)
                                       for identifier, actual, estimate, base in zip(data.loc[valid, 'id'], actuals[valid], estimates[valid], baselines[valid]))
                    if protocol == 'random folds':
                        residual = pd.Series(y - estimates)
                        for measure in args.residual_measures:
                            if measure not in data:
                                continue
                            usable = np.isfinite(data[measure]) & np.isfinite(residual)
                            values, errors = data.loc[usable, measure], residual.loc[usable]
                            correlation = values.corr(errors) if usable.sum() >= 3 and values.std() > 0 and errors.std() > 0 else np.nan
                            residuals.append(dict(measure = measure, level = level, repeat = repeat, n = int(usable.sum()),
                                                  r_with_unexplained_rating = correlation, residual_r_squared = correlation ** 2))
                    log(f'Text benchmark: {level}, repeat {repeat + 1}, {protocol} complete.')
    pd.DataFrame(benchmark, columns = ['test', 'level', 'repeat', 'n', 'R2_out_of_sample']).to_csv(output / 'results_v3_benchmark.csv', index = False)
    pd.DataFrame(residuals, columns = ['measure', 'level', 'repeat', 'n', 'r_with_unexplained_rating', 'residual_r_squared']).to_csv(output / 'benchmark_residuals.csv', index = False)
    pd.DataFrame(selection, columns = ['level', 'repeat', 'test', 'block', 'strength']).to_csv(output / 'ridge_selection.csv', index = False)
    pd.DataFrame(predictions, columns = ['stage', 'model', 'level', 'repeat', 'fold', 'id', 'actual', 'prediction', 'baseline']).to_csv(output / 'predictions.csv', index = False)
    pd.DataFrame(skipped, columns = ['stage', 'level', 'model', 'reason']).to_csv(output / 'skipped_analyses.csv', index = False)

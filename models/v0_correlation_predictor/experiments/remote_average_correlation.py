# file: remote_average_correlation.py
# Compare yearly mean embedding correlation with submission and reviewer novelty labels
# run with `python -m models.v0_correlation_predictor.experiments.remote_average_correlation`

# import for type hinting
from __future__ import annotations

# [SETUP] ===============================================================
DEFAULTS = {'config': './run_config.json', 'results_root': './results',
            'memory_gib': 2.0, 'plot_rows': 5000, 'seed': 42}
# =======================================================================

# import libraries
import argparse
import csv
import math
import random
import sqlite3
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dataset.dataset import CSVDataset
from dataset.submissions.dataset import SubmissionDataset
from models.v0_correlation_predictor.modules.evaluation import CorrelationStatistics
from models.v0_correlation_predictor.remote_pipeline import score_submissions
from models.v0_correlation_predictor.runtime import create_run, limit_memory, memory_report, write_json
from utility.logging import log


# [Main] Run the pipeline, join reviewer labels on disk, then plot each evaluation level
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Evaluate the teammate yearly-average correlation experiment.')
    parser.add_argument('--submissions', type = Path, required = True)
    for name, value in DEFAULTS.items():
        parser.add_argument('--' + name.replace('_', '-'), type = type(value), default = value)
    args = parser.parse_args()
    args.config = Path(args.config)
    if args.plot_rows < 1:
        raise ValueError('The plot sample size must be positive.')
    limit_memory(args.memory_gib)
    out = create_run(Path(args.results_root), 'experiments/remote_average_correlation')
    write_json(out / 'experiment_config.json', {key: str(value) if isinstance(value, Path) else value
                                               for key, value in vars(args).items()})
    pipeline_metrics = score_submissions(args, out)

    # Keep the score lookup on disk, so neither the review join nor plotting requires all rows in RAM.
    lookup_path = out / 'evaluation.sqlite'
    lookup = sqlite3.connect(lookup_path)
    lookup.execute('PRAGMA cache_size = -8192')
    lookup.execute('CREATE TABLE scores (id TEXT PRIMARY KEY, score REAL)')
    for row in CSVDataset(out / 'predictions.csv'):
        lookup.execute('INSERT INTO scores VALUES (?, ?)',
                       (row['Id'], float(row['average_correlation']) if row['average_correlation'] else None))
    lookup.commit()
    rng = random.Random(args.seed)
    reports = {}
    try:
        for level in ('submission', 'reviewer'):
            statistics = CorrelationStatistics()
            points = []
            counts = {'input_rows': 0, 'unmatched_submission': 0, 'unavailable_score': 0, 'invalid_label': 0}
            # Export every paired row; the figures alone use a reproducible reservoir sample.
            with (out / f'{level}_pairs.csv').open('w', encoding = 'utf-8', newline = '') as stream:
                writer = csv.writer(stream)
                writer.writerow(['Id', 'Reviewer', 'average_correlation', 'Novelty'])
                records = CSVDataset(out / 'predictions.csv') if level == 'submission' else SubmissionDataset(args.submissions).reviews()
                for row in records:
                    counts['input_rows'] += 1
                    identifier = row['Id'].strip()
                    matched = lookup.execute('SELECT score FROM scores WHERE id = ?', (identifier,)).fetchone()
                    if matched is None:
                        counts['unmatched_submission'] += 1
                        continue
                    if matched[0] is None:
                        counts['unavailable_score'] += 1
                        continue
                    try:
                        label = float(row.get('Novelty', ''))
                    except (ValueError, TypeError):
                        label = float('nan')
                    if not math.isfinite(label):
                        counts['invalid_label'] += 1
                        continue
                    score = matched[0]
                    statistics.add(score, label)
                    writer.writerow([identifier, row.get('Reviewer', ''), score, label])
                    point = (score, label)
                    if len(points) < args.plot_rows:
                        points.append(point)
                    else:
                        index = rng.randrange(statistics.count)
                        if index < args.plot_rows:
                            points[index] = point
            report = {**statistics.report(), **counts, 'plotted_rows': len(points)}
            reports[level] = report

            # Show the signed relation; squaring Pearson alone conceals an inverse novelty relation.
            fig, ax = plt.subplots(figsize = (7, 5), layout = 'constrained')
            if points:
                x, y = zip(*points)
                ax.scatter(x, y, s = 16, alpha = 0.35, rasterized = True)
            if report['pearson'] is None:
                caption = report['status'].replace('_', ' ')
            else:
                caption = f"Pearson = {report['pearson']:.3f}; Pearson squared = {report['pearson_squared']:.3f}"
            ax.set(xlabel = 'Mean Pearson similarity to earlier-year papers', ylabel = 'Novelty',
                   title = f"{level.capitalize()} level (n = {statistics.count})\n{caption}")
            fig.savefig(out / f'{level}_novelty.png', dpi = 180)
            plt.close(fig)
            log(f'{level.capitalize()} evaluation: {report}')
    finally:
        lookup.close()
    lookup_path.unlink()

    # Report both original evaluation levels without claiming predictive or causal evidence.
    summary = []
    for level, report in reports.items():
        if report['pearson'] is None:
            summary.append(f"{level.capitalize()} level: correlation unavailable ({report['status']}); n = {report['paired_records']}.")
        else:
            direction = 'lower' if report['pearson'] < 0 else 'higher' if report['pearson'] > 0 else 'unchanged'
            summary.append(f"{level.capitalize()} level: Pearson = {report['pearson']:.4f}, squared Pearson = {report['pearson_squared']:.4f}, n = {report['paired_records']}. Higher embedding similarity is associated with {direction} novelty ratings in this sample.")
    summary.extend([
        'The reference set contains all dictionary papers strictly before 1 January of the submission year, with at least the configured minimum number of papers. Pearson centres each embedding across its coordinates. L2 normalisation by our encoder leaves individual Pearson correlations unchanged.',
        'Squared Pearson reproduces the teammate statistic. It is not held-out predictive R-squared. These are descriptive associations without model fitting, calibration or causal claims.',
        'Reviewer-level evaluation weights submissions by their number of available review rows. Those rows are dependent, and repeated reviewers may also be dependent. No independent-observation p-values are reported. The submission-level analysis uses one row per submission.',
        'Only finite score-label pairs enter evaluation. Missing scores, missing labels and unmatched reviews are counted separately in exclusion order. Figures use a reproducible sample; metrics use all valid pairs. Invalid dates and duplicate submission/text IDs fail explicitly through the shared dataset reader.',
        'All submission predictions, paired labels and figures are private results and stay on the remote machine.'
    ])
    (out / 'summary.txt').write_text('\n\n'.join(summary) + '\n', encoding = 'utf-8')
    write_json(out / 'evaluation.json', {'levels': reports, 'pipeline': pipeline_metrics,
                                        'statistic': 'Descriptive Pearson and squared Pearson, not held-out R-squared.'})
    write_json(out / 'COMPLETE.json', {'experiment': 'remote_average_correlation',
                                      'records': pipeline_metrics['records'], **memory_report()})
    log(f'Experiment complete: {out}', 'OK')

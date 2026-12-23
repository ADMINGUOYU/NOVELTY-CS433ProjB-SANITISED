# file: remote_pipeline.py
# Encode private submissions and calculate the yearly average embedding correlation
# run with `python -m models.v0_correlation_predictor.remote_pipeline`

# import for type hinting
from __future__ import annotations

# import libraries
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from dataset.submissions.dataset import SubmissionDataset
from models.v0_correlation_predictor.modules.encoder import Encoder
from models.v0_correlation_predictor.modules.evaluation import CorrelationStatistics
from models.v0_correlation_predictor.network import AverageCorrelationPredictor
from models.v0_correlation_predictor.runtime import create_run, limit_memory, memory_report, write_json
from utility.database import Database
from utility.logging import log
from utility.packer import verify_manifest


# [Function] Write predictions into a pipeline or experiment result directory
def score_submissions(arguments: argparse.Namespace, output: Path) -> dict:
    root = Path(__file__).resolve().parents[2]
    if (root / 'bundle_manifest.json').exists():
        verify_manifest(root)
    config = json.loads(arguments.config.read_text())
    if config['encoder'] != 'openalex_numpy' or config.get('scoring') != 'yearly_average_pearson':
        raise ValueError('Use a v0_correlation_predictor yearly-Pearson bundle.')
    write_json(output / 'run_config.json', {**config, 'memory_gib': arguments.memory_gib})
    encoder = Encoder(root / config['encoder_assets'])
    statistics = CorrelationStatistics()
    statuses: Counter = Counter()
    count = 0

    # Private records are encoded in batches and never inserted into the public dictionary.
    with Database(root / config['database'], readonly = True, chunk_size = config['chunk_size']) as database:
        if database.get_metadata('encoder_fingerprint') != encoder.fingerprint:
            raise ValueError('Database and encoder fingerprints differ; use the matching bundle.')
        if database.get_metadata('public_only') is not True:
            raise ValueError('The reference database must be public-only.')
        predictor = AverageCorrelationPredictor(database, min_prior_pubs = config['min_prior_pubs'])
        dataset = SubmissionDataset(arguments.submissions)
        with (output / 'predictions.csv').open('w', encoding = 'utf-8', newline = '') as stream:
            fields = ['Id', 'Date', 'sub_year', 'prior_count', 'valid_prior_count',
                      'average_correlation', 'status', 'Novelty']
            writer = csv.DictWriter(stream, fieldnames = fields)
            writer.writeheader()
            for batch in dataset.batches(config['batch_size']):
                vectors = encoder.encode(batch)
                for record, vector in zip(batch, vectors):
                    prediction = predictor.predict(record, vector)
                    # Read the label only after prediction; it never reaches the encoder or scorer.
                    try:
                        label = float(record.get('Novelty', ''))
                    except (ValueError, TypeError):
                        label = float('nan')
                    prediction['Novelty'] = label if math.isfinite(label) else None
                    writer.writerow(prediction)
                    count += 1
                    statuses[prediction['status']] += 1
                    if prediction['average_correlation'] is not None and math.isfinite(label):
                        statistics.add(prediction['average_correlation'], label)
                log(f'Scored {count} submissions.')
        if not count:
            raise ValueError('The submission dataset is empty.')
        # Record the reference cohort and undefined-vector counts for each observed submission year.
        years = [{'year': year, 'cutoff': f'{year:04d}-01-01', 'prior_count': total,
                  'valid_prior_count': valid} for year, (total, valid, _) in sorted(predictor.references.items())]
        write_json(output / 'reference_years.json', {'years': years})
    metrics = {'records': count, 'statuses': dict(statuses), 'submission_level': statistics.report(),
               'interpretation': 'Mean embedding Pearson similarity; squared label correlation is descriptive, not predictive R-squared.',
               **memory_report()}
    write_json(output / 'metrics.json', metrics)
    return metrics


# [Function] Run the remote pipeline independently of experiments
def run(arguments: argparse.Namespace) -> Path:
    limit_memory(arguments.memory_gib)
    output = create_run(arguments.results_root, 'remote')
    metrics = score_submissions(arguments, output)
    write_json(output / 'COMPLETE.json', {'records': metrics['records']})
    log(f'Remote scoring complete: {output}', 'OK')
    return output


# [Main] Parse arguments and start the pipeline
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'v0_correlation_predictor remote')
    parser.add_argument('--config', type = Path, default = Path('./run_config.json'))
    parser.add_argument('--submissions', type = Path, required = True)
    parser.add_argument('--results-root', type = Path, default = Path('./results'))
    parser.add_argument('--memory-gib', type = float, default = 2.0)
    run(parser.parse_args())

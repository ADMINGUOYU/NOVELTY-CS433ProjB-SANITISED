# file: remote_pipeline.py
# Score private submissions locally without adding them to prior art
# run with `python -m models.v0_naive_predictor.remote_pipeline`

# import for type hinting
from __future__ import annotations

# import libraries
import argparse
import csv
import math
from pathlib import Path
import json
from dataset.submissions.dataset import SubmissionDataset
from models.v0_naive_predictor.modules.encoder import Encoder
from models.v0_naive_predictor.network import NoveltyPredictor
from models.v0_naive_predictor.runtime import create_run, limit_memory, memory_report, write_json
from utility.database import Database
from utility.logging import log
from utility.packer import verify_manifest


# [Function] Run the pipeline
def run(arguments: argparse.Namespace) -> Path:
    # Apply the memory cap before loading model assets
    limit_memory(arguments.memory_gib)
    root = Path(__file__).resolve().parents[2]
    if (root / 'bundle_manifest.json').exists():
        verify_manifest(root)
    config_path = arguments.config or root / 'run_config.json'
    config = json.loads(config_path.read_text())
    if config['encoder'] != 'openalex_numpy':
        raise ValueError('This pipeline requires an OpenAlex NumPy encoder bundle.')
    encoder = Encoder(root / config['encoder_assets'])
    output = create_run(arguments.results_root or root / 'results', 'remote')
    write_json(output / 'run_config.json', {**config, 'memory_gib': arguments.memory_gib})
    # Accumulate evaluation statistics without retaining all predictions
    totals = [0.0] * 6
    count = 0
    database = Database(root / config['database'], readonly = True, chunk_size = config['chunk_size'])
    try:
        if database.get_metadata('encoder_fingerprint') != encoder.fingerprint:
            raise ValueError('Database and encoder fingerprints differ; use a matching local result bundle.')
        if database.get_metadata('public_only') is not True:
            raise ValueError('The database is not marked as public-only.')
        predictor = NoveltyPredictor(database, config['top_k'], config['decay_per_year'])
        dataset = SubmissionDataset(arguments.submissions)
        with (output / 'predictions.csv').open('w', encoding = 'utf-8', newline = '') as predictions, \
             (output / 'neighbours.jsonl').open('w', encoding = 'utf-8') as evidence:
            fields = ['Id', 'Date', 'novelty_score', 'familiarity', 'prior_count', 'status', 'encoder']
            writer = csv.DictWriter(predictions, fieldnames = fields)
            writer.writeheader()
            for batch in dataset.batches(config['batch_size']):
                vectors = encoder.encode(batch)
                for record, vector in zip(batch, vectors):
                    prediction, neighbours = predictor.predict(record, vector)
                    prediction['encoder'] = config['encoder']
                    writer.writerow(prediction)
                    evidence.write(json.dumps({'Id': record['id'], 'neighbours': neighbours}) + '\n')
                    count += 1
                    # Labels are read only after prediction; no model fitting or private reference insertion occurs.
                    try:
                        target = float(record.get('Novelty', ''))
                    except (ValueError, TypeError):
                        continue
                    if math.isfinite(target):
                        score = prediction['novelty_score']
                        totals = [left + right for left, right in zip(totals, [1, score, target, score * score,
                                                                              target * target, score * target])]
                log(f'Scored {count} submissions.')
        if count == 0:
            raise ValueError('The submission dataset is empty; no completed result is produced.')
        # Calculate correlation only when enough variable labels are available
        n, sx, sy, sxx, syy, sxy = totals
        denominator = max(0.0, n * sxx - sx * sx) * max(0.0, n * syy - sy * sy)
        correlation = (n * sxy - sx * sy) / math.sqrt(denominator) if n >= 3 and denominator > 0 else None
        if correlation is not None:
            correlation = max(-1.0, min(1.0, correlation))
        write_json(output / 'metrics.json', {'records': count, 'labelled_records': int(n),
                                             'pearson_correlation': correlation,
                                             'interpretation': 'Uncalibrated novelty index in [0,1]; not a reviewer-scale prediction.',
                                             'encoder': config['encoder'], **memory_report()})
        write_json(output / 'COMPLETE.json', {'records': count})
        log(f'Remote scoring complete: {output}', 'OK')
        return output
    finally:
        database.close()


# [Main] Parse arguments and start the pipeline
# Entry point
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'v0_naive_predictor remote')
    parser.add_argument('--config', type = Path)
    parser.add_argument('--submissions', type = Path, required = True)
    parser.add_argument('--results-root', type = Path)
    parser.add_argument('--memory-gib', type = float, default = 2.0)
    run(parser.parse_args())

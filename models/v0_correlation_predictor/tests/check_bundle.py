# file: check_bundle.py
# Check the relocated pipeline and reviewer experiment using an offline virtual environment
# run with `python -m models.v0_correlation_predictor.tests.check_bundle --bundle PATH`

# import for type hinting
from __future__ import annotations

# import libraries
import argparse
import csv
import json
import math
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import numpy as np
from dataset.dataset import CSVDataset
from dataset.submissions.dataset import SubmissionDataset
from models.v0_correlation_predictor.modules.encoder import Encoder
from utility.database import Database
from utility.logging import log
from utility.packer import file_digest
from utility.remote_checker.bundle import relocated_bundle


# [Function] Verify portable execution and independent agreement with pairwise Pearson
def check_bundle(bundle: Path, interpreter: str) -> dict:
    bundle = bundle.resolve()
    config = json.loads((bundle / 'run_config.json').read_text())
    with relocated_bundle(bundle, interpreter) as (relocated, temporary, environment):
        database_before = file_digest(relocated / config['database'])
        settings = {'PYTHON': interpreter, 'NUM_THREADS': '1', 'CONFIG': './run_config.json',
                    'SUBMISSIONS': './data/submissions/demo_remote.csv', 'RESULTS_ROOT': './results'}

        # Generate repeated manuscript rows with separate reviewer labels in the single input file.
        # Keep the packed reference fixture unchanged so manifest verification remains meaningful.
        source = list(CSVDataset(relocated / 'data/data_reference/demo_remote.csv'))
        input_path = relocated / settings['SUBMISSIONS']
        input_path.parent.mkdir(parents = True, exist_ok = True)
        with input_path.open('w', newline = '') as stream:
            writer = csv.DictWriter(stream, fieldnames = list(source[0]))
            writer.writeheader()
            for index, row in enumerate(source):
                writer.writerow({**row, 'Reviewer': f'r{index}_a', 'ReviewerAnswer': 1 + index % 5})
                writer.writerow({**row, 'Reviewer': f'r{index}_b', 'ReviewerAnswer': 2 + index % 3})
            writer.writerow({**row, 'Reviewer': 'r_bad_label', 'ReviewerAnswer': 'not a number'})

        # Both launchers run from an unrelated directory with networking disabled for pip.
        paths = ['remote_run.sh', 'experiments/remote_average_correlation.sh']
        for relative in paths:
            launcher = relocated / 'models/v0_correlation_predictor' / relative
            lines = []
            for line in launcher.read_text().splitlines():
                name = line.partition('=')[0]
                lines.append(f'{name}={shlex.quote(settings[name])}' if name in settings else line)
            launcher.write_text('\n'.join(lines) + '\n')
            completed = subprocess.run(['bash', str(launcher)], cwd = temporary, env = environment,
                                       text = True, capture_output = True, timeout = 300)
            if completed.returncode:
                raise RuntimeError(completed.stdout + completed.stderr)
        results = relocated / 'results/v0_correlation_predictor'
        output = sorted((results / 'remote').glob('run_*'))[-1]
        experiment = sorted((results / 'experiments/remote_average_correlation').glob('run_*'))[-1]
        predictions = {row['Id']: row for row in CSVDataset(output / 'predictions.csv')}
        metrics = json.loads((output / 'metrics.json').read_text())
        evaluation = json.loads((experiment / 'evaluation.json').read_text())
        assert (output / 'COMPLETE.json').is_file() and (experiment / 'COMPLETE.json').is_file()
        assert metrics['peak_rss_mib'] < 2048
        assert json.loads((experiment / 'COMPLETE.json').read_text())['peak_rss_mib'] < 2048
        assert file_digest(relocated / config['database']) == database_before
        assert list(CSVDataset(experiment / 'predictions.csv')) == list(CSVDataset(output / 'predictions.csv'))

        # Use original-bundle assets and a direct pairwise formula, independently of the new scorer.
        encoder = Encoder(bundle / config['encoder_assets'])
        dataset = SubmissionDataset(bundle / 'data/data_reference/demo_remote.csv')
        checked, finite = 0, 0
        with Database(bundle / config['database'], readonly = True) as database:
            for batch in dataset.batches(config['batch_size']):
                for record, vector in zip(batch, encoder.encode(batch)):
                    cutoff = record['publication_date'][:4] + '-01-01'
                    cursor = database.connection.execute('SELECT primary_vector FROM entries WHERE publication_date < ?', (cutoff,))
                    total, count, valid = 0.0, 0, 0
                    for (blob,) in cursor:
                        paper = np.frombuffer(blob, dtype = '<f4')
                        count += 1
                        if np.ptp(paper) > 0 and np.ptp(vector) > 0:
                            total += float(np.corrcoef(paper, vector)[0, 1])
                            valid += 1
                    actual = predictions[record['id']]
                    assert int(actual['prior_count']) == count
                    if count >= config['min_prior_pubs'] and valid:
                        assert abs(float(actual['average_correlation']) - total / valid) < 1e-7
                        finite += 1
                    else:
                        assert actual['average_correlation'] == ''
                    checked += 1
        assert checked == metrics['records'] == len(predictions)

        # Independently correlate exported pairs, including repeated submissions at reviewer level.
        for level in ['submission', 'reviewer']:
            pairs = list(CSVDataset(experiment / f'{level}_pairs.csv'))
            report = evaluation['levels'][level]
            assert report['paired_records'] == len(pairs)
            x = np.array([float(row['average_correlation']) for row in pairs])
            y = np.array([float(row['Novelty']) for row in pairs])
            if len(pairs) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0:
                expected = float(np.corrcoef(x, y)[0, 1])
                assert math.isclose(report['pearson'], expected, abs_tol = 1e-7)
                assert math.isclose(report['pearson_squared'], expected ** 2, abs_tol = 1e-7)
            else:
                assert report['pearson'] is None
            assert (experiment / f'{level}_novelty.png').is_file()
        assert evaluation['levels']['reviewer']['unmatched_submission'] == 0
        assert evaluation['levels']['reviewer']['input_rows'] == 2 * len(source) + 1
        shutil.copytree(output, bundle / 'validation/synthetic_remote', dirs_exist_ok = True)
        shutil.copytree(experiment, bundle / 'validation/synthetic_experiment', dirs_exist_ok = True)
        return {'passed': True, 'offline_install': True, 'relocated_path_with_spaces': True,
                'fresh_venv': True, 'database_unchanged': True, 'direct_pearson_matches': True,
                'reviewer_experiment_checked': True, 'records': checked, 'finite_scores': finite,
                'remote_peak_rss_mib': metrics['peak_rss_mib'], 'remote_address_space_limit_gib': 2,
                'scope': 'Synthetic integration check, not novelty prediction performance.'}


# [Main] Save validation evidence alongside the checked bundle
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Check portable yearly-Pearson pipeline and experiments.')
    parser.add_argument('--bundle', type = Path, required = True)
    parser.add_argument('--python', default = sys.executable)
    args = parser.parse_args()
    report = check_bundle(args.bundle, args.python)
    (args.bundle / 'validation_report.json').write_text(json.dumps(report, indent = 2) + '\n')
    log(json.dumps(report, indent = 2))

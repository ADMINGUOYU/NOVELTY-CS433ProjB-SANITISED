# file: check_bundle.py
# Verify a copied run from another working directory using an offline, fresh virtual environment
# run with `python -m models.v0_naive_predictor.tests.check_bundle --bundle PATH`

# import for type hinting
from __future__ import annotations

# import libraries
import argparse
import csv
import json
from pathlib import Path
import shutil
import shlex
import subprocess
import sys
from utility.packer import file_digest
from utility.remote_checker.bundle import relocated_bundle
from models.v0_naive_predictor.modules.encoder import Encoder
from models.v0_naive_predictor.network import NoveltyPredictor
from dataset.submissions.dataset import SubmissionDataset
from utility.database import Database


# [Function] Check a copied run from another working directory using an offline, fresh virtual environment
def check_bundle(bundle: Path, interpreter: str) -> dict:
    bundle = bundle.resolve()
    config = json.loads((bundle / 'run_config.json').read_text())
    with relocated_bundle(bundle, interpreter) as (relocated, temporary, environment):
        database_before = file_digest(relocated / config['database'])

        launcher = relocated / 'models/v0_naive_predictor/remote_run.sh'
        settings = {'PYTHON': interpreter, 'NUM_THREADS': '1',
                    'SUBMISSIONS': './data/data_reference/demo_remote.csv',
                    'CONFIG': './run_config.json', 'RESULTS_ROOT': './results'}
        lines = []
        for line in launcher.read_text().splitlines():
            name = line.partition('=')[0]
            lines.append(f'{name}={shlex.quote(settings[name])}' if name in settings else line)
        launcher.write_text('\n'.join(lines) + '\n')
        completed = subprocess.run(['bash', str(relocated / 'models/v0_naive_predictor/remote_run.sh')],
                                   cwd = temporary, env = environment, text = True, capture_output = True, timeout = 180)
        if completed.returncode:
            raise RuntimeError(completed.stdout + completed.stderr)
        runs = sorted((relocated / 'results/v0_naive_predictor/remote').glob('run_*'))
        output = runs[-1]
        metrics = json.loads((output / 'metrics.json').read_text())
        assert (output / 'COMPLETE.json').is_file()
        assert metrics['peak_rss_mib'] < 2048
        assert file_digest(relocated / config['database']) == database_before
        with (output / 'predictions.csv').open() as stream:
            predictions = {row['Id']: row for row in csv.DictReader(stream)}
        for line in (output / 'neighbours.jsonl').read_text().splitlines():
            evidence = json.loads(line)
            when = predictions[evidence['Id']]['Date']
            neighbours = evidence['neighbours']
            assert all(row['publication_date'] < when for row in neighbours)
            assert neighbours == sorted(neighbours, key = lambda row: (row['publication_date'], row['id']))
        # Compare moved execution with direct API calls using the original bundle assets.
        encoder = Encoder(bundle / config['encoder_assets'])
        records = SubmissionDataset(bundle / 'data/data_reference/demo_remote.csv')
        checked = 0
        with Database(bundle / config['database'], readonly = True) as database:
            predictor = NoveltyPredictor(database, config['top_k'], config['decay_per_year'])
            for record in records:
                expected, _ = predictor.predict(record, encoder.encode([record])[0])
                actual = predictions[record['id']]
                assert abs(expected['novelty_score'] - float(actual['novelty_score'])) < 1e-7
                checked += 1
        assert checked == metrics['records'] == len(predictions)
        # Keep only synthetic output evidence in the requested result folder, never its disposable venv.
        shutil.copytree(output, bundle / 'validation' / 'synthetic_remote', dirs_exist_ok = True)
        return {'passed': True, 'offline_install': True, 'relocated_path_with_spaces': True,
                'fresh_venv': True, 'database_unchanged': True, 'direct_api_predictions_match': True,
                'strict_prior_art_checked': True, 'records': checked,
                'remote_peak_rss_mib': metrics['peak_rss_mib'],
                'remote_address_space_limit_gib': 2, 'scope': 'Synthetic arrangement test, not tagger performance.'}


# [Main] Run the model check and save its report with the bundle
# Entry point
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Test and record portable bundle execution.')
    parser.add_argument('--bundle', type = Path, required = True)
    parser.add_argument('--python', default = sys.executable)
    arguments = parser.parse_args()
    report = check_bundle(arguments.bundle, arguments.python)
    (arguments.bundle / 'validation_report.json').write_text(json.dumps(report, indent = 2) + '\n')
    print(json.dumps(report, indent = 2))

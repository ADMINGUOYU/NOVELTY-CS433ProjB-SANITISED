# file: dataset.py
# Disk-backed join for private submission metadata and text
# This dataset is inferred to be the private submission dataset
# [USE WITH CARE]
# NOTE: sqlite3 is standard python3 library, no need to install

# import for type hinting
from __future__ import annotations

# import libraries
import json
import math
import sqlite3
import tempfile
from pathlib import Path
from collections.abc import Iterator
from typing import Any
from dataset.dataset import Dataset, CSVDataset
from utility.dates import date_string

# [SETUP] Fields repeated for each reviewer response in the combined table
MANUSCRIPT_FIELDS = ('Id', 'Date', 'Revision', 'Type', 'Novelty', 'Title', 'Abstract')
NOVELTY_PROMPT = 'Interestingness, innovativeness, and novelty'
NOVELTY_SCORES = {'completely inadequate': 1, 'weak': 2, 'modest': 3,
                  'strong': 4, 'very strong': 5}


# [Override] Class (SubmissionDataset) - one manuscript per ID, independent of review count
class SubmissionDataset(Dataset):

    def __init__(self, submissions: str | Path) -> None:
        self.submissions = Path(submissions)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        # Use an on-disk lookup to avoid retaining all manuscripts in memory.
        # Repeated reviewer rows must agree on every manuscript field.
        with tempfile.TemporaryDirectory(prefix = 'novelty_submission_') as temporary:
            connection = sqlite3.connect(str(Path(temporary) / 'records.sqlite'))
            try:
                connection.execute('CREATE TABLE manuscripts (id TEXT PRIMARY KEY, payload TEXT NOT NULL)')
                for row in CSVDataset(self.submissions):
                    missing = set(MANUSCRIPT_FIELDS) - row.keys()
                    if missing:
                        raise ValueError(f'Missing manuscript columns: {sorted(missing)}.')
                    manuscript = {name: row[name] for name in MANUSCRIPT_FIELDS}
                    identifier = manuscript['Id'].strip()
                    if not identifier:
                        raise ValueError('Empty Id in submission table.')
                    manuscript['Id'] = identifier
                    payload = json.dumps(manuscript)
                    existing = connection.execute('SELECT payload FROM manuscripts WHERE id = ?', (identifier,)).fetchone()
                    if existing is not None:
                        if existing[0] != payload:
                            raise ValueError(f'Conflicting manuscript fields for Id {identifier}.')
                        continue
                    connection.execute('INSERT INTO manuscripts VALUES (?, ?)', (identifier, payload))
                connection.commit()

                # Validate the whole file before yielding; reviewers never enter encoder inputs.
                for (payload,) in connection.execute('SELECT payload FROM manuscripts ORDER BY rowid'):
                    manuscript = json.loads(payload)
                    yield {**manuscript, 'id': manuscript['Id'], 'title': manuscript['Title'],
                           'abstract': manuscript['Abstract'], 'journal': '',
                           'publication_date': date_string(manuscript['Date']), 'is_public': False}
            finally:
                connection.close()

    # [Function] Read individual novelty answers without using the manuscript-level label
    def reviews(self) -> Iterator[dict[str, Any]]:
        # Keep each reviewer once per manuscript; reject conflicting duplicate answers.
        with tempfile.TemporaryDirectory(prefix = 'novelty_reviews_') as temporary:
            connection = sqlite3.connect(str(Path(temporary) / 'reviews.sqlite'))
            try:
                connection.execute('CREATE TABLE reviews (id TEXT, reviewer TEXT, answer TEXT, PRIMARY KEY (id, reviewer))')
                for row in CSVDataset(self.submissions):
                    missing = {'Id', 'Reviewer', 'ReviewerPrompt', 'ReviewerAnswer'} - row.keys()
                    if missing:
                        raise ValueError(f'Missing review columns: {sorted(missing)}.')
                    if row['ReviewerPrompt'].strip() != NOVELTY_PROMPT:
                        continue
                    identifier, reviewer = row['Id'].strip(), row['Reviewer'].strip()
                    if not identifier or not reviewer:
                        raise ValueError('Novelty responses require non-empty Id and Reviewer.')
                    answer = row['ReviewerAnswer'].strip().lower()
                    previous = connection.execute('SELECT answer FROM reviews WHERE id = ? AND reviewer = ?',
                                                  (identifier, reviewer)).fetchone()
                    if previous is not None:
                        if previous[0] != answer:
                            raise ValueError(f'Conflicting reviewer answers for Id {identifier}, Reviewer {reviewer}.')
                        continue
                    connection.execute('INSERT INTO reviews VALUES (?, ?, ?)', (identifier, reviewer, answer))
                    score = NOVELTY_SCORES.get(answer)
                    if score is None:
                        try:
                            score = float(answer)
                        except ValueError:
                            score = None
                    if score is not None and (not math.isfinite(score) or not 1 <= score <= 5):
                        score = None
                    # Novelty here is the parsed reviewer response, not the CSV's manuscript label
                    yield {'Id': identifier, 'Reviewer': reviewer, 'Novelty': score}
            finally:
                connection.close()

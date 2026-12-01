# file: dataset.py
# Re-iterable PeerRead manuscript records with typed ORIGINALITY labels

from __future__ import annotations

# import libraries
from collections.abc import Iterator
import json
from typing import Any
from models.novelty_nlp.dataset.dataset import CSVDataset
from utility.dates import date_string


# [Class] PeerReadDataset
class PeerReadDataset(CSVDataset):

    """
    Preserve all papers and source fields; an unlabelled paper has ORIGINALITY = None.
    """

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for row in super().__iter__():
            if not row['id'].strip():
                raise ValueError('PeerRead records require a manuscript ID.')
            # Reviews are labels/metadata only; encoder inputs are title and abstract.
            yield {**row, 'is_public': True,
                   'publication_date': date_string(row['publication_date']) if row['publication_date'] else None,
                   'venue_year': int(row['venue_year']),
                   'ORIGINALITY': float(row['ORIGINALITY']) if row['ORIGINALITY'] else None,
                   'ORIGINALITY_scores': json.loads(row['ORIGINALITY_scores']),
                   'ORIGINALITY_count': int(row['ORIGINALITY_count']),
                   'ORIGINALITY_std': float(row['ORIGINALITY_std']) if row['ORIGINALITY_std'] else None,
                   'review_count': int(row['review_count'])}

# file: dataset.py
# Re-iterable public NLP records with canonical encoder inputs and preserved source fields

# import for type hinting
from __future__ import annotations

# import libraries
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from models.novelty_nlp.dataset.dataset import CSVDataset
from utility.dates import date_string


# [Class] OpenAlexDataset
class OpenAlexDataset(CSVDataset):

    def __iter__(self) -> Iterator[dict[str, Any]]:
        # The journal field contains the full venue name, not its arbitrary short code.
        for row in super().__iter__():
            identifier = row['openalex_id'].strip()
            if not identifier:
                raise ValueError('Public records require an OpenAlex ID.')
            yield {**row, 'id': identifier, 'title': row['title'], 'abstract': row['abstract'],
                   'journal': row['journal'], 'publication_date': date_string(row['publication_date']),
                   'is_public': True}

# file: dataset.py
# Canonical public-paper records retaining all original CSV fields

# import for type hinting
from __future__ import annotations

# import libraries
from collections.abc import Iterator
from typing import Any
from dataset.dataset import CSVDataset
from utility.dates import date_string


# [Override] Class (OpenAlexDataset) - variant of `CSVDataset` for OpenAlex public-paper records
class OpenAlexDataset(CSVDataset):
    def __iter__(self) -> Iterator[dict[str, Any]]:
        # Add canonical fields without discarding the underlying public metadata.
        for row in super().__iter__():
            identifier = row.get('openalex_id', row.get('id', '')).strip()
            if not identifier:
                raise ValueError('Public records require openalex_id or id.')
            yield {**row, 'id': identifier, 'title': row.get('title', ''),
                   'abstract': row.get('abstract', ''), 'journal': row.get('journal', ''),
                   'publication_date': date_string(row['publication_date']), 'is_public': True}

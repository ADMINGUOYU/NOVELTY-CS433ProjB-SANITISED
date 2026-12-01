# file: dataset.py
# Uniform streaming dataset interface and validated CSV reader (tabular data)
# [API] should be C++ equivalent (Abstract Base Class - ABC)

# import for type hinting
from __future__ import annotations

# import libraries
from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any
import csv
from pathlib import Path


# Class (Dataset)
class Dataset(ABC):

    """
    Re-iterable, streaming dataset API; each record preserves every source field.
    """

    # Abstract method for iterating over the dataset
    @abstractmethod
    def __iter__(self) -> Iterator[dict[str, Any]]:
        raise NotImplementedError

    # Method for batching the dataset
    # Keep only one small batch in memory, regardless of corpus size
    def batches(self, batch_size: int = 16) -> Iterator[list[dict[str, Any]]]:
        # error checking
        if batch_size < 1:
            raise ValueError('Batch size must be positive.')
        # batch collector
        batch = []
        # self-iterating (overload needed)
        for record in self:
            batch.append(record)
            # yield when batch is full
            if len(batch) == batch_size:
                yield batch
                batch = []
        # for any remaining records, yield the last batch
        if batch:
            yield batch


# Class (CSVDataset) - variant of `Dataset` for CSV files
class CSVDataset(Dataset):
    
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def __iter__(self) -> Iterator[dict[str, str]]:
        # Preserve quoted newlines and reject malformed tables rather than shifting fields.
        with self.path.open(encoding = 'utf-8-sig', newline = '') as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
                raise ValueError(f'Missing or duplicate CSV headers in {self.path}.')
            for index, row in enumerate(reader, start = 2):
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f'Malformed CSV record {index} in {self.path}.')
                yield row

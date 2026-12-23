# file: network.py
# Mean embedding Pearson correlation with all papers from earlier calendar years

# import for type hinting
from __future__ import annotations

# import libraries
import numpy as np
from utility.database import Database
from utility.dates import date_string


# [Class] AverageCorrelationPredictor
class AverageCorrelationPredictor:

    """
    Reproduce the teammate's yearly reference rule without a full corpus matrix.
    """

    def __init__(self, database: Database, min_prior_pubs: int = 50) -> None:
        if min_prior_pubs < 1:
            raise ValueError('The minimum prior-paper count must be positive.')
        self.database = database
        self.minimum = min_prior_pubs
        self.dimension = database.get_metadata('primary_dimension')
        if self.dimension is None:
            raise ValueError('The reference database is empty.')
        self.references: dict[int, tuple[int, int, np.ndarray]] = {}

    # [Function] Cache a mean of centred, unit-length paper vectors for each year
    def reference(self, year: int) -> tuple[int, int, np.ndarray]:
        if year not in self.references:
            cursor = self.database.connection.execute(
                'SELECT primary_vector FROM entries WHERE publication_date < ?', (f'{year:04d}-01-01',))
            total = np.zeros(self.dimension, dtype = np.float64)
            count, valid = 0, 0
            while rows := cursor.fetchmany(self.database.chunk_size):
                matrix = np.stack([np.frombuffer(row[0], dtype = '<f4') for row in rows]).astype(np.float64)
                matrix -= matrix.mean(axis = 1, keepdims = True)
                norms = np.linalg.norm(matrix, axis = 1)
                usable = np.isfinite(norms) & (norms > 0)
                total += (matrix[usable] / norms[usable, None]).sum(axis = 0)
                count += len(rows)
                valid += int(usable.sum())
            # Dotting with this mean equals the mean of individual Pearson correlations.
            # Constant paper vectors are omitted, matching nanmean in the original analysis.
            self.references[year] = (count, valid, total / valid if valid else total)
        return self.references[year]

    # [Function] Score one submission against its strictly earlier-year reference set
    def predict(self, record: dict, embedding: np.ndarray) -> dict:
        when = date_string(record['publication_date'])
        year = int(when[:4])
        vector = np.asarray(embedding, dtype = np.float64)
        if vector.shape != (self.dimension,) or not np.isfinite(vector).all():
            raise ValueError('A finite embedding with the reference dimension is required.')
        vector = vector - vector.mean()
        norm = np.linalg.norm(vector)
        count, valid, mean = self.reference(year)
        score, status = None, 'ok'
        if count < self.minimum:
            status = 'insufficient_prior_papers'
        elif not valid:
            status = 'constant_reference_embeddings'
        elif norm == 0:
            status = 'constant_submission_embedding'
        else:
            score = float(np.clip(mean @ (vector / norm), -1, 1))
        return {'Id': record['id'], 'Date': when, 'sub_year': year,
                'prior_count': count, 'valid_prior_count': valid,
                'average_correlation': score, 'status': status}

# file: network.py
# Cosine prior-art retrieval and exponentially time-discounted novelty
# Local baseline; reference_date can be an explicitly recorded venue-year approximation

# import for type hinting
from __future__ import annotations

# import libraries
from datetime import date
import math
from utility.database import Database


# [Class] NoveltyPredictor
class NoveltyPredictor:
    # [Function] Initialise model state
    def __init__(self, database: Database | None, top_k: int = 20, decay_per_year: float = 0.1,
                 scoring_method: str = 'time_decay_sum') -> None:
        # Validate retrieval and decay settings
        if not 1 <= top_k <= 10000 or not math.isfinite(decay_per_year) or decay_per_year < 0:
            raise ValueError('Invalid top-k or decay configuration.')
        if scoring_method not in ('time_decay_sum', 'similarity_sum', 'max_similarity'):
            raise ValueError('Unknown scoring method.')
        self.scoring_method = scoring_method
        self.database = database
        self.top_k = top_k
        self.decay = decay_per_year

    # [Function] Retrieve prior art and calculate novelty
    def predict(self, record: dict, embedding) -> tuple[dict, list[dict]]:
        if self.database is None:
            raise ValueError('A database is required for retrieval; use score_neighbours for cached evidence.')
        # Retrieve by cosine first, then expose a chronological sequence of strictly prior public works.
        neighbours = self.database.query(embedding, top_k = self.top_k, before = record['reference_date'],
                                         metric = 'cosine', exclude_id = record['id'])
        return self.score_neighbours(record, neighbours)

    # [Function] Re-score cached retrieval without changing neighbour selection
    def score_neighbours(self, record: dict, neighbours: list[dict]) -> tuple[dict, list[dict]]:
        neighbours = [dict(item) for item in neighbours]
        # Restore cosine rank because saved evidence is ordered chronologically.
        neighbours.sort(key = lambda item: (-item['value'], item['id']))
        if len(neighbours) > self.top_k:
            neighbours = neighbours[:self.top_k]
        # Aggregate the same positive similarities under the selected rule.
        familiarity = 0.0
        for rank, neighbour in enumerate(neighbours, start = 1):
            age = (date.fromisoformat(record['reference_date'])
                   - date.fromisoformat(neighbour['publication_date'])).days / 365.0
            if age <= 0:
                raise ValueError('Retrieval returned a non-prior paper.')
            similarity = max(0.0, min(1.0, neighbour['value']))
            contribution = similarity * math.exp(-self.decay * age) if self.scoring_method == 'time_decay_sum' else similarity
            familiarity = max(familiarity, contribution) if self.scoring_method == 'max_similarity' else familiarity + contribution
            neighbour.update({'similarity_rank': rank, 'age_years': age, 'contribution': contribution})
        neighbours.sort(key = lambda item: (item['publication_date'], item['id']))
        # Sum methods use an exponential index; maximum similarity uses its complement.
        prediction = {'id': record['id'], 'reference_date': record['reference_date'],
                      'novelty_score': 1 - familiarity if self.scoring_method == 'max_similarity' else math.exp(-familiarity), 'familiarity': familiarity,
                      'prior_count': len(neighbours), 'status': 'ok' if neighbours else 'no_prior_art'}
        return prediction, neighbours

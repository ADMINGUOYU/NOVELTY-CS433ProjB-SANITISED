# file: evaluation.py
# Stable streaming Pearson statistics for finite score-label pairs

# import for type hinting
from __future__ import annotations

# import libraries
import math


# [Class] CorrelationStatistics
class CorrelationStatistics:

    """
    Accumulate descriptive correlation without retaining the evaluation dataset.
    """

    def __init__(self) -> None:
        self.count = 0
        self.mean_x = self.mean_y = 0.0
        self.xx = self.yy = self.xy = 0.0

    # [Function] Add one finite pair with a numerically stable centred update
    def add(self, score: float, label: float) -> None:
        if not math.isfinite(score) or not math.isfinite(label):
            raise ValueError('Correlation statistics require finite pairs.')
        self.count += 1
        dx, dy = score - self.mean_x, label - self.mean_y
        self.mean_x += dx / self.count
        self.mean_y += dy / self.count
        self.xx += dx * (score - self.mean_x)
        self.yy += dy * (label - self.mean_y)
        self.xy += dx * (label - self.mean_y)

    # [Function] Report signed association and its square, retaining undefined cases
    def report(self) -> dict:
        correlation, status = None, 'ok'
        if self.count < 3:
            status = 'insufficient_pairs'
        elif self.xx <= 0 or self.yy <= 0:
            status = 'constant_values'
        else:
            correlation = max(-1.0, min(1.0, self.xy / math.sqrt(self.xx * self.yy)))
        return {'paired_records': self.count, 'pearson': correlation,
                'pearson_squared': correlation ** 2 if correlation is not None else None, 'status': status}

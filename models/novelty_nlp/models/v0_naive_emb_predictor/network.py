# file: network.py
# Regression networks operating on retrieved embeddings followed by the query

from __future__ import annotations

# import libraries
import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence


# [Class] SequenceRegressor - retain neighbour order and end each sequence with its query
class SequenceRegressor(nn.Module):

    """
    A single small GRU over shared PCA coordinates; padding never enters the recurrence.
    """

    def __init__(self, dimension: int, hidden: int = 16, dropout: float = 0.2) -> None:
        super().__init__()
        self.gru = nn.GRU(dimension, hidden, batch_first = True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, neighbours: Tensor, query: Tensor, mask: Tensor) -> Tensor:
        # Neighbours occupy a contiguous prefix; put the query immediately after the valid prefix.
        if neighbours.ndim != 3 or query.shape != (len(neighbours), neighbours.shape[2]):
            raise ValueError('Expected neighbour (batch, k, dimension) and query (batch, dimension) tensors.')
        if mask.shape != neighbours.shape[:2] or mask.dtype != torch.bool:
            raise ValueError('A boolean neighbour mask matching (batch, k) is required.')
        lengths = mask.sum(dim = 1)
        expected = torch.arange(neighbours.shape[1], device = mask.device)[None, :] < lengths[:, None]
        if not torch.equal(mask, expected):
            raise ValueError('Valid neighbours must form a contiguous prefix.')
        sequence = torch.cat((neighbours, query[:, None, :]), dim = 1).clone()
        sequence[torch.arange(len(query), device = query.device), lengths] = query
        packed = pack_padded_sequence(sequence, (lengths + 1).cpu(), batch_first = True, enforce_sorted = False)
        _, hidden = self.gru(packed)
        return self.head(hidden[-1]).squeeze(-1)

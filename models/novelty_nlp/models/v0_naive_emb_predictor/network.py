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
    A single small GRU or LSTM over shared PCA coordinates; padding never enters the recurrence.
    """

    def __init__(self, dimension: int, hidden: int = 16, dropout: float = 0.2, recurrent: str = 'gru') -> None:
        super().__init__()
        if recurrent not in ('gru', 'lstm'):
            raise ValueError('The recurrent network must be gru or lstm.')
        self.recurrent = recurrent
        # Keep the original GRU state keys compatible with existing checkpoints.
        if recurrent == 'gru':
            self.gru = nn.GRU(dimension, hidden, batch_first = True)
        else:
            self.lstm = nn.LSTM(dimension, hidden, batch_first = True)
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
        if self.recurrent == 'gru':
            _, hidden = self.gru(packed)
        else:
            # LSTM returns hidden and cell states; regress from the final hidden state.
            _, (hidden, _) = self.lstm(packed)
        return self.head(hidden[-1]).squeeze(-1)

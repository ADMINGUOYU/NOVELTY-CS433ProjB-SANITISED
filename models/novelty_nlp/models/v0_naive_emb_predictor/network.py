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


# [Class] TemporalTransformerRegressor - switchable branches with one shared attention architecture
class TemporalTransformerRegressor(nn.Module):

    """
    Attend to historical papers and regress from the final query token.
    Dates are continuous years from a fixed epoch. No sequence-position encoding is used.
    """

    def __init__(self, dimension: int, width: int = 32, heads: int = 2, layers: int = 1,
                 dropout: float = 0.2, frequencies: int = 4, min_period: float = 1.0,
                 max_period: float = 64.0, absolute_scale: float = 10.0,
                 semantics: bool = True, relative: bool = False, absolute: bool = False,
                 learn_frequencies: bool = True) -> None:
        super().__init__()
        if min(dimension, width, heads, layers, frequencies) < 1 or width % heads:
            raise ValueError('Positive dimensions are required; width must be divisible by heads.')
        if not 0 <= dropout < 1 or not 0 < min_period <= max_period or absolute_scale <= 0:
            raise ValueError('Invalid dropout, Fourier periods or absolute-time scale.')
        self.semantics, self.relative, self.absolute = semantics, relative, absolute
        self.absolute_scale = absolute_scale
        periods = torch.logspace(torch.log10(torch.tensor(min_period)), torch.log10(torch.tensor(max_period)), frequencies)
        self.log_frequencies = nn.Parameter(torch.log(2 * torch.pi / periods), requires_grad = learn_frequencies)
        self.semantic_projection = nn.Linear(dimension, width)
        self.role = nn.Embedding(2, 4)
        # Allocate every branch in every arm, including disabled ones, to match initial shared weights.
        self.fusion = nn.Linear(width + 2 * frequencies + 1 + 1 + 4, width)
        block = nn.TransformerEncoderLayer(width, heads, dim_feedforward = 2 * width,
                                           dropout = dropout, batch_first = True, norm_first = True)
        self.transformer = nn.TransformerEncoder(block, layers, norm = nn.LayerNorm(width), enable_nested_tensor = False)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, 1))

    def forward(self, semantic: Tensor, times: Tensor, valid: Tensor) -> Tensor:
        if semantic.ndim != 3 or times.shape != semantic.shape[:2] or valid.shape != times.shape:
            raise ValueError('Expected semantic (batch, tokens, dimension) and matching times/mask.')
        if valid.dtype != torch.bool or not valid[:, -1].all():
            raise ValueError('A boolean mask and a valid final query token are required.')
        # Clear padding before projections so arbitrary padded content cannot affect predictions.
        semantic = semantic.masked_fill(~valid[..., None], 0)
        times = torch.where(valid, times, times[:, -1:])
        projected = self.semantic_projection(semantic)
        # remove semantics if not requested
        if not self.semantics:
            projected = torch.zeros_like(projected)
        ages = times[:, -1:] - times
        if torch.any(ages < -1e-5):
            raise ValueError('A historical token cannot be later than the query.')
        ages = ages.clamp_min(0)
        # Fourier features model multiple time scales; log-age also supplies a non-periodic signal.
        phases = ages[..., None] * self.log_frequencies.clamp(-10, 5).exp()
        temporal = torch.cat([phases.cos(), phases.sin()], dim = -1) / (len(self.log_frequencies) ** 0.5)
        temporal = torch.cat([temporal, torch.log1p(ages)[..., None]], dim = -1)
        # Remove temporal features if not requested
        if not self.relative:
            temporal = torch.zeros_like(temporal)
        # Remove absolute-time features if not requested
        if not self.absolute:
            calendar = torch.zeros_like(times[..., None])
        else:
            calendar = (times / self.absolute_scale)[..., None]
        roles = torch.zeros_like(valid, dtype = torch.long)
        roles[:, -1] = 1
        tokens = self.fusion(torch.cat([projected, temporal, calendar, self.role(roles)], dim = -1))
        # Bidirectional attention is appropriate for the set available at the query cutoff.
        # The residual inside the Transformer preserves direct query-semantic information.
        output = self.transformer(tokens, src_key_padding_mask = ~valid)
        return self.head(output[:, -1]).squeeze(-1)

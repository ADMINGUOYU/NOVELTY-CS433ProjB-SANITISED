# file: network.py
# Regression network for retrieved publication sequences with switchable time features
# Temporal features:
# - Semantic embeddings of retrieved papers
# - Relative time features
# - Absolute time features
# NOTE: you may turn them on or off when creating the network object

# for type hinting
from __future__ import annotations

# import libraries
import torch
from torch import Tensor, nn


# [Class] TemporalTransformerRegressor - shared network for temporal feature ablations
class TemporalTransformerRegressor(nn.Module):

    """
    Attend to retrieved papers and regress from the final submission token.
    """

    def __init__(
            self,
            dimension: int,                 # input embedding dimension
            width: int = 32,                # hidden width of the transformer
            heads: int = 2,                 # number of attention heads
            layers: int = 1,                # number of transformer layers
            dropout: float = 0.2,           # dropout probability for the transformer and final head
            frequencies: int = 4,           # number of Fourier frequencies for relative time features
            min_period: float = 1.0,        # minimum Fourier period for relative time features
            max_period: float = 64.0,       # maximum Fourier period for relative time features
            absolute_scale: float = 10.0,   # scale for absolute time features
            semantics: bool = True,         # whether to use semantic embeddings of retrieved papers
            relative: bool = False,         # whether to use relative time features
            absolute: bool = False,         # whether to use absolute time features
            learn_frequencies: bool = True  # whether to learn the Fourier frequencies for relative time features
    ) -> None:
        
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

        # For all configurations, we initialise all layers disregarding if we used it or not
        self.fusion = nn.Linear(width + 2 * frequencies + 1 + 1 + 4, width)
        block = nn.TransformerEncoderLayer(width, heads, dim_feedforward = 2 * width,
                                           dropout = dropout, batch_first = True, norm_first = True)
        self.transformer = nn.TransformerEncoder(block, layers, norm = nn.LayerNorm(width), enable_nested_tensor = False)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, 1))

    def forward(self, semantic: Tensor, times: Tensor, valid: Tensor) -> Tensor:
        
        if semantic.ndim != 3 or times.shape != semantic.shape[:2] or valid.shape != times.shape:
            raise ValueError('Expected semantic (batch, tokens, dimension) and matching times/mask.')
        if valid.dtype != torch.bool or not valid[:, -1].all():
            raise ValueError('A boolean mask and a valid final submission token are required.')
        
        # Remove padded values before projections and give padding the query date
        semantic = semantic.masked_fill(~valid[..., None], 0)
        times = torch.where(valid, times, times[:, -1:])
        projected = self.semantic_projection(semantic)  # project semantics (paper embeddings)
        # remove semantics if not requested
        if not self.semantics:
            projected = torch.zeros_like(projected)
        ages = times[:, -1:] - times  # compute relative ages of retrieved papers to the query date
        if torch.any(ages < -1e-5):   # sanity check (our database should have already handled this)
            raise ValueError('A retrieved paper cannot be later than the submission cutoff.')
        ages = ages.clamp_min(0)      # clamp to zero (for numerical stability)
        # [RELATIVE] Fourier and log-age features encode relative distance from the query date.
        # use decomposed Fourier features to encode relative time differences,
        # then concatenate with log-age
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
            # [ABSOLUTE] absolute time features encode the submission date
            # of each retrieved paper
            calendar = (times / self.absolute_scale)[..., None]

        # roles: (flag) 0 for retrieved papers, 1 for the final submission token
        roles = torch.zeros_like(valid, dtype = torch.long)
        roles[:, -1] = 1

        # create the token for the final attention layer (transformer)
        tokens = self.fusion(torch.cat([projected, temporal, calendar, self.role(roles)], dim = -1))
        
        # NOTE: All selected public papers were eligible at the query date,
        # so bidirectional attention is valid
        output = self.transformer(tokens, src_key_padding_mask = ~valid)

        # Return the final submission token's output for regression
        return self.head(output[:, -1]).squeeze(-1)

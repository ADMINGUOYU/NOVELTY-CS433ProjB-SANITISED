# file: layers.py
# Small shared inference-only NumPy layers
# TODO: consider extending to layers with back propagation for training

# import for type hinting
from __future__ import annotations

# import libraries
import numpy as np


# [Function] Dense layer with optional bias and activation
def dense(x: np.ndarray,
          weight: np.ndarray,
          bias: np.ndarray | None = None,
          activation: str = 'linear'
    ) -> np.ndarray:
    # x: (batch, input_dim)
    # weight: (input_dim, output_dim)
    # bias: (output_dim,)
    result = x @ weight
    if bias is not None:
        result = result + bias
    return activate(result, activation)


# [Function] Activation functions
def activate(x: np.ndarray, activation: str) -> np.ndarray:
    if activation == 'linear':
        return x
    if activation == 'relu':
        return np.maximum(x, 0)
    if activation == 'tanh':
        return np.tanh(x)
    if activation == 'sigmoid':
        return np.exp(-np.logaddexp(0, -x))
    if activation == 'softmax':
        exponents = np.exp(x - x.max(axis = -1, keepdims = True))
        return exponents / exponents.sum(axis = -1, keepdims = True)
    raise ValueError(f'Unsupported activation: {activation}')

# file: numpy_graph.py
# Explicit inference-only NumPy graph operations;
# This file is supposed to run TensorFlow models with Numpy (with limited capacity)
# [WARNING] unsupported layers will fail

# import for type hinting
from __future__ import annotations

# import libraries
import json
from pathlib import Path
import numpy as np


# [Class] NumpyGraph - inference-only NumPy graph operations
class NumpyGraph:

    """
    Inference-only NumPy graph operations;
    """

    def __init__(self, directory: str | Path) -> None:
        # loads the model.json (metadata)
        self.directory = Path(directory).resolve()
        self.manifest = json.loads((self.directory / 'model.json').read_text())
        if self.manifest.get('format') != 'numpy_graph_v1':
            raise ValueError('Unsupported converted model format.')
        # loads the model weights (numpy arrays)
        self.weights = {}
        for name, relative in self.manifest['weights'].items():
            path = (self.directory / relative).resolve()
            if self.directory not in path.parents:
                raise ValueError('Model weights must remain inside the model folder.')
            self.weights[name] = np.load(path, mmap_mode = 'r', allow_pickle = False)

    # NOTE: The graph must be explicitly exported;
    # NOTE: unknown operations fail rather than approximate silently
    def __call__(self, inputs: dict[str, np.ndarray], output: str | None = None) -> np.ndarray:
        # get the target output (the final output node)
        target = output or self.manifest['output']
        # values -> dictionary of intermediate results (init with inputs)
        values = dict(inputs)
        # iterate through the graph nodes in order
        for node in self.manifest['nodes']:
            # fetch the node name, operation, and arguments
            name, operation = node['name'], node['op']
            arguments = [values[key] for key in node['inputs']]
            x = arguments[0]
            # switch on the operation type
            if operation == 'embedding':
                result = self.weights[node['weight']][x]
            elif operation == 'mean':
                result = x.mean(axis = node['axis'], keepdims = node.get('keepdims', False))
            elif operation == 'flatten':
                result = x.reshape(len(x), -1)
            elif operation == 'concatenate':
                result = np.concatenate(arguments, axis = node.get('axis', -1))
            elif operation == 'dense':
                result = x @ self.weights[node['weight']]
                if node.get('bias'):
                    result = result + self.weights[node['bias']]
            elif operation == 'identity':
                result = x
            else:
                # Unsupported operation
                raise NotImplementedError(f'Unsupported NumPy graph operation: {operation}')
            # apply the activation function if specified
            activation = node.get('activation', 'linear')
            if activation == 'relu':
                result = np.maximum(result, 0)
            elif activation == 'sigmoid':
                result = np.exp(-np.logaddexp(0, -result))
            elif activation != 'linear':
                raise NotImplementedError(f'Unsupported activation: {activation}')
            # append the result to the values dictionary
            values[name] = result
            # return at the target output node
            if name == target:
                return np.asarray(result, dtype = np.float32)
        # error fallback
        raise ValueError(f'Output node {target!r} is not present in the graph.')

# file: numpy_graph.py
# Model-private NumPy graph engine; independent of pretrained_models.

# import for type hinting
from __future__ import annotations

# import libraries
import json
from pathlib import Path
import numpy as np


# [Class] NumpyGraph
class NumpyGraph:
    
    """
    Explicit, inference-only graph format for the planned tagger conversion.
    """

    # [Function] Initialise model state
    def __init__(self, directory: str | Path) -> None:
        # Load the graph specification from the model folder
        self.directory = Path(directory).resolve()
        self.manifest = json.loads((self.directory / 'model.json').read_text())
        if self.manifest.get('format') != 'numpy_graph_v1':
            raise ValueError('Unsupported converted model format.')
        # Memory-map weight arrays to avoid eager copies
        self.weights = {}
        for name, relative in self.manifest['weights'].items():
            path = (self.directory / relative).resolve()
            if self.directory not in path.parents:
                raise ValueError('Model weights must remain inside the model folder.')
            self.weights[name] = np.load(path, mmap_mode = 'r', allow_pickle = False)

    # [Function] Evaluate the graph to the requested output
    def __call__(self, inputs: dict[str, np.ndarray], output: str | None = None) -> np.ndarray:
        # The graph must be explicitly exported; unknown operations fail rather than approximate silently.
        target = output or self.manifest['output']
        values = dict(inputs)
        for node in self.manifest['nodes']:
            name, operation = node['name'], node['op']
            arguments = [values[key] for key in node['inputs']]
            x = arguments[0]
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
                raise NotImplementedError(f'Unsupported NumPy graph operation: {operation}')
            # Apply the activation specified by this graph node
            activation = node.get('activation', 'linear')
            if activation == 'relu':
                result = np.maximum(result, 0)
            elif activation == 'sigmoid':
                result = np.exp(-np.logaddexp(0, -result))
            elif activation != 'linear':
                raise NotImplementedError(f'Unsupported activation: {activation}')
            values[name] = result
            if name == target:
                return np.asarray(result, dtype = np.float32)
        raise ValueError(f'Output node {target!r} is not present in the graph.')

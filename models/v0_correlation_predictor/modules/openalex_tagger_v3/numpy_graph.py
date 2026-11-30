# file: numpy_graph.py
# Inference-only NumPy operations for the converted OpenAlex V3 model
# COPIED from: pretrained_models/openalex_tagger_v3/modules/numpy_graph.py

# import for type hinting
from __future__ import annotations

# import libraries
from collections import Counter
import json
from pathlib import Path
import numpy as np


# [Class] NumpyGraph - evaluate an exported inference graph
class NumpyGraph:

    """
    Memory-mapped weights and bounded batches for CPU inference.
    """

    # [Function] Load the generated graph and its weight arrays
    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory).resolve()
        self.manifest = json.loads((self.directory / 'model.json').read_text())
        if self.manifest.get('format') != 'numpy_graph_v1':
            raise ValueError('Unsupported converted model format.')
        self.weights = {}
        for name, relative in self.manifest['weights'].items():
            path = (self.directory / relative).resolve()
            if self.directory not in path.parents:
                raise ValueError('Model weights must remain inside the model folder.')
            self.weights[name] = np.load(path, mmap_mode = 'r', allow_pickle = False)

    # [Function] Evaluate only as far as the requested output
    def __call__(self, inputs: dict[str, np.ndarray], output: str | None = None) -> np.ndarray:
        target = output or self.manifest['output']
        batch_size = len(next(iter(inputs.values())))
        limit = self.manifest.get('inference_batch_size', batch_size)
        if batch_size > limit:
            return np.concatenate([self({name: value[start:start + limit] for name, value in inputs.items()}, target)
                                   for start in range(0, batch_size, limit)], axis = 0)

        # Release activations after their last consumer; the classifier is skipped for embeddings.
        names = [node['name'] for node in self.manifest['nodes']]
        if target not in names:
            raise ValueError(f'Output node {target!r} is not present in the graph.')
        nodes = self.manifest['nodes'][:names.index(target) + 1]
        uses = Counter(key for node in nodes for key in node['inputs'])
        values = dict(inputs)
        for node in nodes:
            name, operation = node['name'], node['op']
            arguments = [values[key] for key in node['inputs']]
            x = arguments[0]
            if operation == 'embedding':
                result = self.weights[node['weight']][x]
            elif operation == 'add':
                result = x + (self.weights[node['weight']] if 'weight' in node else arguments[1])
            elif operation == 'mean':
                result = x.mean(axis = node['axis'], keepdims = node.get('keepdims', False))
            elif operation == 'flatten':
                result = x.reshape(len(x), -1)
            elif operation == 'concatenate':
                result = np.concatenate(arguments, axis = node.get('axis', -1))
            elif operation == 'dense':
                result = x @ self.weights[node['weight']]
                if node.get('bias'):
                    result += self.weights[node['bias']]
            elif operation == 'layer_norm':
                mean = x.mean(axis = -1, keepdims = True)
                variance = np.mean(np.square(x - mean), axis = -1, keepdims = True)
                scale = self.weights[node['gamma']] / np.sqrt(variance + node['epsilon'])
                result = x * scale + (self.weights[node['beta']] - mean * scale)
            elif operation == 'attention':
                # Match Keras multi-head attention: scale queries, softmax over keys, then project.
                prefix = node['prefix']
                projections = []
                for component in ('query', 'key', 'value'):
                    kernel = self.weights[prefix + '/' + component + '/einsum/Einsum']
                    bias = self.weights[prefix + '/' + component + '/add']
                    projections.append(np.einsum('abc,cde->abde', x, kernel, optimize = True) + bias)
                query, key, value = projections
                query *= np.float32(node['scale'])
                scores = np.einsum('aecd,abcd->acbe', key, query, optimize = True)
                scores -= scores.max(axis = -1, keepdims = True)
                np.exp(scores, out = scores)
                scores /= scores.sum(axis = -1, keepdims = True)
                attended = np.einsum('acbe,aecd->abcd', scores, value, optimize = True)
                result = np.einsum('abcd,cde->abe', attended,
                                   self.weights[prefix + '/attention_output/einsum/Einsum'], optimize = True)
                result += self.weights[prefix + '/attention_output/add']
                del projections, query, key, value, scores, attended
            elif operation == 'identity':
                result = x
            else:
                raise NotImplementedError(f'Unsupported NumPy graph operation: {operation}')

            # Apply only the activation exported for this node.
            activation = node.get('activation', 'linear')
            if activation == 'relu':
                result = np.maximum(result, 0)
            elif activation == 'sigmoid':
                result = np.exp(-np.logaddexp(0, -result))
            elif activation != 'linear':
                raise NotImplementedError(f'Unsupported activation: {activation}')
            values[name] = result
            for key in node['inputs']:
                uses[key] -= 1
                if uses[key] == 0:
                    del values[key]
            if name == target:
                return np.asarray(result, dtype = np.float32)
        raise ValueError(f'Output node {target!r} is not present in the graph.')

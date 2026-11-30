# file: tensorflow_graph.py
# TensorFlow execution of verified V3 weights for local CPU or CUDA inference

# import for type hinting
from __future__ import annotations

# import libraries
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from utility.logging import log


# [Class] TensorFlowGraph
class TensorFlowGraph:

    """
    Evaluate the verified embedding graph with TensorFlow and the requested device
    """

    def __init__(self, directory: str | Path, device: str = '/GPU:0') -> None:
        self.directory = Path(directory).resolve()
        self.manifest = json.loads((self.directory / 'model.json').read_text())
        if self.manifest.get('format') != 'numpy_graph_v1':
            raise ValueError('Unsupported converted model format.')
        self.device = device
        # Allocate GPU memory as needed, without a fixed budget or reserving other workloads' memory.
        for gpu in tf.config.list_physical_devices('GPU'):
            tf.config.experimental.set_memory_growth(gpu, True)
        if device.upper().startswith('/GPU:'):
            index = int(device.rsplit(':', 1)[1])
            if index < 0 or index >= len(tf.config.list_physical_devices('GPU')):
                raise ValueError(f'{device} is unavailable; install the v0 CUDA requirements or select /CPU:0.')
        # Preserve float32 precision so local embeddings agree with the remote NumPy encoder.
        tf.config.experimental.enable_tensor_float_32_execution(False)
        target = self.manifest['embedding_output']
        names = [node['name'] for node in self.manifest['nodes']]
        self.nodes = self.manifest['nodes'][:names.index(target) + 1]
        required = set()
        for node in self.nodes:
            required.update(node[key] for key in ('weight', 'bias', 'gamma', 'beta') if node.get(key))
            if node['op'] == 'attention':
                required.update(name for name in self.manifest['weights'] if name.startswith(node['prefix'] + '/'))
        # NumPy reads the portable weight files only; all neural-network operations run in TensorFlow.
        self.weights = {}
        with tf.device(self.device):
            for name in sorted(required):
                path = (self.directory / self.manifest['weights'][name]).resolve()
                if self.directory not in path.parents:
                    raise ValueError('Model weights must remain inside the model folder.')
                self.weights[name] = tf.constant(np.load(path, allow_pickle = False), dtype = tf.float32)
        lengths = {'paper_title_ids': self.manifest['preprocessing']['title_length'],
                   'abstract_ids': self.manifest['preprocessing']['abstract_length'],
                   'journal_id': 1, 'doc_type_id': 1}
        signature = {name: tf.TensorSpec([None, length], tf.int64) for name, length in lengths.items()}
        self.infer = tf.function(self._forward, input_signature = [signature], autograph = False)
        self.version = tf.__version__
        log(f'Local encoder: TensorFlow {self.version} on {self.device}.')

    # [Function] Trace the inference operations once for batches of any length
    def _forward(self, inputs: dict[str, tf.Tensor]) -> tf.Tensor:
        with tf.device(self.device):
            values = dict(inputs)
            for node in self.nodes:
                arguments = [values[name] for name in node['inputs']]
                x = arguments[0]
                operation = node['op']
                if operation == 'embedding':
                    result = tf.gather(self.weights[node['weight']], x)
                elif operation == 'add':
                    result = x + (self.weights[node['weight']] if 'weight' in node else arguments[1])
                elif operation == 'mean':
                    result = tf.reduce_mean(x, axis = node['axis'], keepdims = node.get('keepdims', False))
                elif operation == 'flatten':
                    result = tf.reshape(x, [tf.shape(x)[0], -1])
                elif operation == 'concatenate':
                    result = tf.concat(arguments, axis = node.get('axis', -1))
                elif operation == 'dense':
                    result = tf.linalg.matmul(x, self.weights[node['weight']])
                    if node.get('bias'):
                        result = result + self.weights[node['bias']]
                elif operation == 'layer_norm':
                    mean, variance = tf.nn.moments(x, axes = [-1], keepdims = True)
                    scale = self.weights[node['gamma']] * tf.math.rsqrt(variance + node['epsilon'])
                    result = x * scale + (self.weights[node['beta']] - mean * scale)
                elif operation == 'attention':
                    prefix = node['prefix']
                    projections = []
                    for component in ('query', 'key', 'value'):
                        part = prefix + '/' + component
                        projections.append(tf.einsum('abc,cde->abde', x, self.weights[part + '/einsum/Einsum'])
                                           + self.weights[part + '/add'])
                    query, key, value = projections
                    scores = tf.einsum('aecd,abcd->acbe', key, query * node['scale'])
                    attended = tf.einsum('acbe,aecd->abcd', tf.nn.softmax(scores, axis = -1), value)
                    result = tf.einsum('abcd,cde->abe', attended,
                                       self.weights[prefix + '/attention_output/einsum/Einsum'])
                    result = result + self.weights[prefix + '/attention_output/add']
                elif operation == 'identity':
                    result = x
                else:
                    raise NotImplementedError(f'Unsupported TensorFlow graph operation: {operation}')
                activation = node.get('activation', 'linear')
                if activation == 'relu':
                    result = tf.nn.relu(result)
                elif activation == 'sigmoid':
                    result = tf.nn.sigmoid(result)
                elif activation != 'linear':
                    raise NotImplementedError(f'Unsupported activation: {activation}')
                values[node['name']] = result
            return values[self.manifest['embedding_output']]

    # [Function] Return host arrays for the shared SQLite interface, without splitting the batch
    def __call__(self, inputs: dict[str, np.ndarray], output: str | None = None) -> np.ndarray:
        if output is not None and output != self.manifest['embedding_output']:
            raise ValueError('The local TensorFlow graph exposes only the embedding output.')
        return self.infer({name: tf.convert_to_tensor(value, dtype = tf.int64) for name, value in inputs.items()}).numpy()

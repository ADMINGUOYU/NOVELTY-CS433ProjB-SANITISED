# file: convert_openalex_tagger_v3.py
# Convert the downloaded V3 model and check NumPy outputs against TensorFlow.
# run with `python -m pretrained_models.openalex_tagger_v3.convert_openalex_tagger_v3`

# import for type hinting
from __future__ import annotations

# [SETUP] ====================================
# Downloaded SavedModel; its sibling .pkl files provide the original vocabularies
SOURCE_PATH = './data/openalex_tagger_v3/original/model'
# New output folder; existing converted assets are never overwritten
OUTPUT_PATH = './data/openalex_tagger_v3/converted'

# Fixed architecture of the inspected OpenAlex concept tagger V3 release
# Title and abstract share a word embedding, but have separate transformer stacks
TITLE_LENGTH = 32
ABSTRACT_LENGTH = 256
HIDDEN_DIMENSION = 64
ENCODER_LAYERS = 4
ATTENTION_HEADS = 6
KEY_DIMENSION = 10
FEEDFORWARD_DIMENSION = 1024
EMBEDDING_DIMENSION = 1024
CONCEPT_COUNT = 65027
NORMALISATION_EPSILON = 1e-6
# Upstream preprocessing uses 0 for padding, 1 for unknown and 2 for missing text
# Text is lowercased and stripped of punctuation; journals are only lowercased
DOC_TYPE = 'Journal'
VOCABULARY_FILES = {'text': 'paper_title_vocab.pkl', 'journal': 'journal_name_vocab.pkl',
                    'doc_type': 'doc_type_vocab.pkl'}
VOCABULARY_ROWS = {'text': 282999, 'journal': 44964, 'doc_type': 9}
# Bound NumPy activation memory regardless of the caller's requested batch size
INFERENCE_BATCH_SIZE = 4
# [TEST] tolerance
# Numerical agreement tolerances for float32 inference on the two implementations
PARITY_RTOL = 1e-4
PARITY_ATOL = 1e-5
# ============================================

# import libraries
import argparse
import json
from pathlib import Path
import pickle
import re
from tempfile import TemporaryDirectory
import numpy as np
from pretrained_models.openalex_tagger_v3.model import load_original
from pretrained_models.openalex_tagger_v3.model_numpy import OpenAlexTaggerNumpy
from utility.packer import file_digest
from utility.logging import log


# [Function] Export the fixed V3 architecture and verify it against the original graph
def convert(source: Path, output: Path) -> None:
    """
    Read downloaded assets and produce a self-contained, parity-checked NumPy model.
    """
    if output.exists():
        raise FileExistsError(output)

    # Read the official downloaded vocabularies; no hand-written conversion JSON is needed.
    vocabulary = {}
    for name, filename in VOCABULARY_FILES.items():
        with (source.parent / filename).open('rb') as stream:
            vocabulary[name] = pickle.load(stream)
        values = vocabulary[name]
        if (not isinstance(values, dict) or values.get('[UNK]') != 1 or values.get('[NONE]') != 2
                or set(values.values()) != set(range(1, VOCABULARY_ROWS[name]))):
            raise ValueError(f'Unexpected V3 vocabulary: {filename}')

    # Build the inference graph in Python, with explicit upstream tensor names and shapes.
    nodes, shapes = [], {}
    inputs = {'paper_title_ids': TITLE_LENGTH, 'abstract_ids': ABSTRACT_LENGTH, 'doc_type_id': 1, 'journal_id': 1}
    for branch, tensor, table in [('title', 'paper_title_ids', 'text'), ('abstract', 'abstract_ids', 'text'),
                                   ('doc_type', 'doc_type_id', 'doc_type'), ('journal', 'journal_id', 'journal')]:
        weight = ('title' if table == 'text' else branch) + '_embedding/embedding_lookup'
        shapes[weight] = (VOCABULARY_ROWS[table], HIDDEN_DIMENSION)
        nodes.append({'name': branch + '_raw', 'op': 'embedding', 'inputs': [tensor], 'weight': weight})

    # V3 attends to all positions, including padding; there is no attention or pooling mask.
    for branch, length, offset in [('title', TITLE_LENGTH, 0), ('abstract', ABSTRACT_LENGTH, 8)]:
        shapes[branch + '_positions'] = (length, HIDDEN_DIMENSION)
        previous = branch + '_positioned'
        nodes.append({'name': previous, 'op': 'add', 'inputs': [branch + '_raw'], 'weight': branch + '_positions'})
        for layer in range(ENCODER_LAYERS):
            prefix = f'{branch}_encoder_{layer}'
            attention = prefix + '/multiheadattention'
            for component in ('query', 'key', 'value', 'attention_output'):
                part = attention + '/' + component
                shapes[part + '/einsum/Einsum'] = ((ATTENTION_HEADS, KEY_DIMENSION, HIDDEN_DIMENSION)
                                                  if component == 'attention_output'
                                                  else (HIDDEN_DIMENSION, ATTENTION_HEADS, KEY_DIMENSION))
                shapes[part + '/add'] = ((HIDDEN_DIMENSION,) if component == 'attention_output'
                                        else (ATTENTION_HEADS, KEY_DIMENSION))
            nodes.append({'name': attention, 'op': 'attention', 'inputs': [previous],
                          'prefix': attention, 'scale': float(np.float32(KEY_DIMENSION ** -0.5))})
            nodes.append({'name': prefix + '_att_sum', 'op': 'add', 'inputs': [previous, attention]})
            for stage in ('att', 'ffn'):
                norm = prefix + '/' + stage + '_layernormalization'
                shapes[norm + '/batchnorm/mul'] = shapes[norm + '/batchnorm'] = (HIDDEN_DIMENSION,)
                nodes.append({'name': norm, 'op': 'layer_norm', 'inputs': [prefix + '_' + stage + '_sum'],
                              'gamma': norm + '/batchnorm/mul', 'beta': norm + '/batchnorm',
                              'epsilon': NORMALISATION_EPSILON})
                if stage == 'att':
                    previous = norm
                    for index, (width_in, width_out) in enumerate([(HIDDEN_DIMENSION, FEEDFORWARD_DIMENSION),
                                                                   (FEEDFORWARD_DIMENSION, HIDDEN_DIMENSION)]):
                        number = offset + 2 * layer + index
                        dense = prefix + '/ffn/dense' + (f'_{number}' if number else '')
                        shapes[dense + '/Tensordot'] = (width_in, width_out)
                        shapes[dense + '/BiasAdd'] = (width_out,)
                        nodes.append({'name': dense, 'op': 'dense', 'inputs': [previous],
                                      'weight': dense + '/Tensordot', 'bias': dense + '/BiasAdd',
                                      'activation': 'relu' if index == 0 else 'linear'})
                        previous = dense
                    nodes.append({'name': prefix + '_ffn_sum', 'op': 'add', 'inputs': [norm, previous]})
                previous = norm

    # Concatenate along the sequence axis: metadata, encoded sequences, then raw word embeddings.
    previous = 'combined'
    nodes.append({'name': previous, 'op': 'concatenate', 'axis': 1,
                  'inputs': ['doc_type_raw', 'journal_raw', 'title_encoder_3/ffn_layernormalization',
                             'abstract_encoder_3/ffn_layernormalization', 'title_raw', 'abstract_raw']})
    for layer, (width_in, width_out) in enumerate([(HIDDEN_DIMENSION, 2048), (2048, EMBEDDING_DIMENSION),
                                                   (EMBEDDING_DIMENSION, EMBEDDING_DIMENSION)], start = 1):
        # Mean pooling follows dense_2 and its normalisation, before dense_3.
        if layer == 3:
            nodes.append({'name': 'pooled', 'op': 'mean', 'inputs': [previous], 'axis': 1})
            previous = 'pooled'
        dense, norm = f'dense_{layer}', f'layer_norm_{layer}'
        weight = dense + ('/MatMul' if layer == 3 else '/Tensordot')
        shapes[weight], shapes[dense + '/BiasAdd'] = (width_in, width_out), (width_out,)
        shapes[norm + '/batchnorm/mul'] = shapes[norm + '/batchnorm'] = (width_out,)
        nodes.append({'name': dense, 'op': 'dense', 'inputs': [previous], 'weight': weight,
                      'bias': dense + '/BiasAdd', 'activation': 'relu'})
        nodes.append({'name': norm, 'op': 'layer_norm', 'inputs': [dense], 'gamma': norm + '/batchnorm/mul',
                      'beta': norm + '/batchnorm', 'epsilon': NORMALISATION_EPSILON})
        previous = norm
    shapes['cls/MatMul'], shapes['cls/BiasAdd'] = (EMBEDDING_DIMENSION, CONCEPT_COUNT), (CONCEPT_COUNT,)
    nodes.append({'name': 'cls', 'op': 'dense', 'inputs': [previous], 'weight': 'cls/MatMul',
                  'bias': 'cls/BiasAdd', 'activation': 'sigmoid'})
    manifest = {'format': 'numpy_graph_v1', 'release': 'openalex_concept_tagger_v3', 'inputs': list(inputs),
                'nodes': nodes, 'weights': {}, 'output': 'cls', 'embedding_output': 'layer_norm_3',
                'inference_batch_size': INFERENCE_BATCH_SIZE,
                'preprocessing': {'title_length': TITLE_LENGTH, 'abstract_length': ABSTRACT_LENGTH, 'doc_type': DOC_TYPE}}

    # Generate repeatable checks covering missing, unknown, full-length and ordinary text inputs.
    random = np.random.default_rng(433)
    cases = {name: np.zeros((8, length), dtype = np.int64) for name, length in inputs.items()}
    for name in ('paper_title_ids', 'abstract_ids'):
        cases[name][1, 0] = 2
        cases[name][2] = 1
        cases[name][3] = random.integers(3, VOCABULARY_ROWS['text'], size = inputs[name])
        cases[name][4] = VOCABULARY_ROWS['text'] - 1
        for row, text in enumerate(['Novelty and innovation in organisations.',
                                     'Neural networks predict brain activity from natural images.',
                                     'Economic growth, strategic management and scientific discovery.'], start = 5):
            tokens = re.sub(r'[^a-zA-Z0-9 ]+', ' ', text.lower()).split()
            cases[name][row, :len(tokens)] = [vocabulary['text'].get(token, 1) for token in tokens]
    cases['journal_id'][:, 0] = [0, 2, 1, 3, VOCABULARY_ROWS['journal'] - 1, 3, 100, 1000]
    cases['doc_type_id'][:, 0] = [0, 2, 1, 3, 8, 3, 3, 3]

    # Stage assets separately so a failed conversion cannot leave a verified-looking output folder.
    output.parent.mkdir(parents = True, exist_ok = True)
    with TemporaryDirectory(prefix = output.name + '_', dir = output.parent) as temporary:
        destination = Path(temporary) / 'assets'
        destination.mkdir()
        log('Loading the original V3 inference graph.')
        with load_original(source) as (session, original_inputs, tensors):
            if set(original_inputs) != set(inputs):
                raise ValueError('Unexpected V3 input names.')
            for name, tensor in original_inputs.items():
                if tensor.shape.as_list() != [None, inputs[name]] or tensor.dtype.name != 'int64':
                    raise ValueError(f'Unexpected V3 input: {name}')
            log('Exporting word embeddings, transformer weights and classification head.')
            for index, (name, shape) in enumerate(shapes.items()):
                if name.endswith('_positions'):
                    operation = 'tf.__operators__.add_1/AddV2' if name.startswith('abstract') else 'tf.__operators__.add/AddV2'
                    tensor = tensors[operation].op.inputs[1]
                else:
                    tensor = tensors[name + '/ReadVariableOp']
                array = session.run(tensor)
                if array.shape != shape or array.dtype != np.float32 or not np.isfinite(array).all():
                    raise ValueError(f'Unexpected V3 weight: {name}, shape {array.shape}')
                filename = f'weight_{index:04d}.npy'
                np.save(destination / filename, array, allow_pickle = False)
                manifest['weights'][name] = filename
            del array
            (destination / 'model.json').write_text(json.dumps(manifest, indent = 2) + '\n')
            (destination / 'vocabulary.json').write_text(json.dumps(vocabulary) + '\n')

            # Probe the actual penultimate layer and independently retain serving-signature predictions.
            expected_embeddings, expected_probabilities = [], []
            for row in range(8):
                feed = {original_inputs[name]: value[row:row + 1] for name, value in cases.items()}
                embedding, probabilities, serving = session.run(
                    [tensors['layer_norm_3/batchnorm/add_1'], tensors['cls/Sigmoid'], tensors['serving_cls']], feed_dict = feed)
                np.testing.assert_allclose(probabilities, serving, rtol = PARITY_RTOL, atol = PARITY_ATOL, equal_nan = False)
                expected_embeddings.append(embedding)
                expected_probabilities.append(serving)
            expected_embedding = np.concatenate(expected_embeddings)
            expected_cls = np.concatenate(expected_probabilities)

        # Check the converted batched graph after closing the TensorFlow session.
        log('Checking eight input cases against TensorFlow embeddings and concept probabilities.')
        converted = OpenAlexTaggerNumpy(destination)
        actual_embedding = converted(cases, output = manifest['embedding_output'])
        actual_cls = converted(cases)
        np.testing.assert_equal(actual_embedding.shape, (8, EMBEDDING_DIMENSION))
        np.testing.assert_allclose(actual_embedding, expected_embedding, rtol = PARITY_RTOL, atol = PARITY_ATOL, equal_nan = False)
        np.testing.assert_allclose(actual_cls, expected_cls, rtol = PARITY_RTOL, atol = PARITY_ATOL, equal_nan = False)
        np.savez(destination / 'reference.npz', **cases, expected_embedding = expected_embedding, expected_cls = expected_cls)
        evidence = {'verified': True, 'embedding_dimension': EMBEDDING_DIMENSION, 'cases': 8,
                    'rtol': PARITY_RTOL, 'atol': PARITY_ATOL,
                    'embedding_max_absolute_error': float(np.max(np.abs(actual_embedding - expected_embedding))),
                    'classifier_max_absolute_error': float(np.max(np.abs(actual_cls - expected_cls))),
                    'model_sha256': file_digest(destination / 'model.json'),
                    'reference_sha256': file_digest(destination / 'reference.npz'),
                    'files': {path.name: file_digest(path) for path in destination.iterdir() if path.is_file()}}
        (destination / 'verification.json').write_text(json.dumps(evidence, indent = 2) + '\n')
        destination.rename(output)
    log(f'Exported verified V3 assets to {output}; embedding error = {evidence["embedding_max_absolute_error"]:.3g}.', level = 'OK')


# [Main] Apply setup defaults or command-line overrides
# Entry point
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Convert the downloaded OpenAlex V3 model with built-in configuration.',
                                     formatter_class = argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--source', type = Path, default = SOURCE_PATH,
                        help = 'SavedModel folder; downloaded vocabulary files must be in its parent folder.')
    parser.add_argument('--output', type = Path, default = OUTPUT_PATH, help = 'New folder for verified NumPy assets.')
    arguments = parser.parse_args()
    convert(arguments.source, arguments.output)

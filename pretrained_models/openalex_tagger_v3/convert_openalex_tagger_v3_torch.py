# file: convert_openalex_tagger_v3_torch.py
# Convert the original TensorFlow SavedModel to verified native PyTorch weights
# run with `python -m pretrained_models.openalex_tagger_v3.convert_openalex_tagger_v3_torch`

from __future__ import annotations

# [SETUP] ====================================
# Original SavedModel and its sibling upstream vocabularies
SOURCE_PATH = './data/openalex_tagger_v3/original/model'
OUTPUT_PATH = './data/openalex_tagger_v3/converted_torch'
VOCABULARY_FILES = {'text': 'paper_title_vocab.pkl', 'journal': 'journal_name_vocab.pkl',
                    'doc_type': 'doc_type_vocab.pkl'}

# Deterministic float32 parity checks against the original serving graph
RANDOM_SEED = 433
PARITY_RTOL = 1e-4
PARITY_ATOL = 1e-5
# ============================================

# import libraries
import argparse
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import numpy as np
import torch
from pretrained_models.openalex_tagger_v3.model_torch import (
    OpenAlexTagger, TITLE_LENGTH, ABSTRACT_LENGTH, VOCABULARY_ROWS, ENCODER_LAYERS,
)
from pretrained_models.openalex_tagger_v3.model import load_original
from utility.logging import log


# [Function] Map every upstream inference tensor to a PyTorch parameter and verify outputs
def convert(source: Path, output: Path) -> None:
    """
    Publish converted assets only after embedding and classifier parity checks pass.
    """
    if output.exists():
        raise FileExistsError(output)
    vocabulary = {}
    for name, filename in VOCABULARY_FILES.items():
        # These trusted pickle files are the original assets already downloaded by the project.
        with (source.parent / filename).open('rb') as stream:
            values = pickle.load(stream)
        if (not isinstance(values, dict) or values.get('[UNK]') != 1 or values.get('[NONE]') != 2
                or set(values.values()) != set(range(1, VOCABULARY_ROWS[name]))):
            raise ValueError(f'Unexpected V3 vocabulary: {filename}.')
        vocabulary[name] = values
    model = OpenAlexTagger(include_classifier = True).eval()
    model.vocabulary = vocabulary

    # Map PyTorch parameter names to original graph reads and the required axis transformation.
    mapping = {}
    for table, prefix in (('text', 'title'), ('journal', 'journal'), ('doc_type', 'doc_type')):
        mapping[f'{table}_embedding.weight'] = (f'{prefix}_embedding/embedding_lookup', 'identity')
    for branch, offset in (('title', 0), ('abstract', 8)):
        mapping[branch + '_positions'] = (branch + '_positions', 'identity')
        for layer in range(ENCODER_LAYERS):
            target = f'{branch}_encoders.{layer}'
            original = f'{branch}_encoder_{layer}'
            for component in ('query', 'key', 'value', 'output'):
                upstream = 'attention_output' if component == 'output' else component
                prefix = f'{original}/multiheadattention/{upstream}'
                mapping[f'{target}.attention.{component}.weight'] = (
                    prefix + '/einsum/Einsum', 'attention_output' if component == 'output' else 'attention_input')
                mapping[f'{target}.attention.{component}.bias'] = (prefix + '/add', 'flatten')
            for stage in ('att', 'ffn'):
                prefix = f'{original}/{stage}_layernormalization'
                mapping[f'{target}.{stage}_norm.weight'] = (prefix + '/batchnorm/mul', 'identity')
                mapping[f'{target}.{stage}_norm.bias'] = (prefix + '/batchnorm', 'identity')
            for index, name in enumerate(('ffn_in', 'ffn_out')):
                number = offset + 2 * layer + index
                prefix = original + '/ffn/dense' + (f'_{number}' if number else '')
                mapping[f'{target}.{name}.weight'] = (prefix + '/Tensordot', 'transpose')
                mapping[f'{target}.{name}.bias'] = (prefix + '/BiasAdd', 'identity')
    for layer in range(1, 4):
        prefix = f'dense_{layer}'
        mapping[prefix + '.weight'] = (prefix + ('/MatMul' if layer == 3 else '/Tensordot'), 'transpose')
        mapping[prefix + '.bias'] = (prefix + '/BiasAdd', 'identity')
        prefix = f'layer_norm_{layer}'
        mapping[prefix + '.weight'] = (prefix + '/batchnorm/mul', 'identity')
        mapping[prefix + '.bias'] = (prefix + '/batchnorm', 'identity')
    mapping['classifier.weight'] = ('cls/MatMul', 'transpose')
    mapping['classifier.bias'] = ('cls/BiasAdd', 'identity')
    if set(mapping) != set(model.state_dict()):
        raise ValueError('Incomplete PyTorch parameter mapping.')

    # Include ordinary text, missing text, unknown tokens, full sequences and boundary IDs.
    records = [
        {'title': 'Neural language models', 'abstract': 'Learning representations for natural language processing.',
         'journal': 'Computational Linguistics'},
        {'title': '', 'abstract': '', 'journal': ''},
        {'title': 'zzzzunknownword', 'abstract': 'zzzzunknownword', 'journal': 'zzzzunknownjournal'},
    ]
    ordinary = model.tokenise(records)
    random = np.random.default_rng(RANDOM_SEED)
    lengths = {'paper_title_ids': TITLE_LENGTH, 'abstract_ids': ABSTRACT_LENGTH, 'doc_type_id': 1, 'journal_id': 1}
    cases = {}
    for name, length in lengths.items():
        table = 'text' if name in ('paper_title_ids', 'abstract_ids') else name.removesuffix('_id')
        limit = VOCABULARY_ROWS[table]
        values = np.zeros((8, length), dtype = np.int64)
        values[:3] = ordinary[name].numpy()
        values[4] = 1
        values[5] = random.integers(3, limit, size = length)
        values[6] = limit - 1
        values[7] = 2
        cases[name] = values

    log('Loading original TensorFlow V3 weights on CPU.')
    with load_original(source) as (session, inputs, tensors):
        for name, length in lengths.items():
            if inputs[name].shape.as_list() != [None, length] or inputs[name].dtype.name != 'int64':
                raise ValueError(f'Unexpected source input: {name}.')
        with torch.no_grad():
            for index, (name, parameter) in enumerate(model.named_parameters(), start = 1):
                original, operation = mapping[name]
                if original.endswith('_positions'):
                    node = 'tf.__operators__.add_1/AddV2' if original.startswith('abstract') else 'tf.__operators__.add/AddV2'
                    tensor = tensors[node].op.inputs[1]
                else:
                    tensor = tensors[original + '/ReadVariableOp']
                array = session.run(tensor)
                if operation == 'attention_input':
                    array = array.reshape(array.shape[0], -1).T
                elif operation == 'attention_output':
                    array = array.reshape(-1, array.shape[-1]).T
                elif operation == 'transpose':
                    array = array.T
                elif operation == 'flatten':
                    array = array.reshape(-1)
                if array.shape != tuple(parameter.shape) or array.dtype != np.float32 or not np.isfinite(array).all():
                    raise ValueError(f'Invalid source weight for {name}: {array.shape}.')
                parameter.copy_(torch.from_numpy(np.ascontiguousarray(array)))
                if index % 40 == 0:
                    log(f'Converted {index}/{len(mapping)} parameter tensors.')
        del array
        expected_embeddings, expected_probabilities = [], []
        for row in range(8):
            feed = {inputs[name]: values[row:row + 1] for name, values in cases.items()}
            embedding, probabilities, serving = session.run(
                [tensors['layer_norm_3/batchnorm/add_1'], tensors['cls/Sigmoid'], tensors['serving_cls']], feed_dict = feed)
            np.testing.assert_allclose(probabilities, serving, rtol = PARITY_RTOL, atol = PARITY_ATOL)
            expected_embeddings.append(embedding)
            expected_probabilities.append(serving)
            log(f'TensorFlow reference case {row + 1}/8 complete.')
    expected_embedding = np.concatenate(expected_embeddings)
    expected_cls = np.concatenate(expected_probabilities)

    log('Checking native PyTorch embeddings and concept probabilities against TensorFlow.')
    actual_embeddings, actual_probabilities = [], []
    with torch.inference_mode():
        for start in range(0, 8, 2):
            batch = {name: torch.from_numpy(values[start:start + 2]) for name, values in cases.items()}
            actual_embeddings.append(model(batch).numpy())
            actual_probabilities.append(model(batch, output = 'probabilities').numpy())
    actual_embedding = np.concatenate(actual_embeddings)
    actual_cls = np.concatenate(actual_probabilities)
    np.testing.assert_allclose(actual_embedding, expected_embedding, rtol = PARITY_RTOL, atol = PARITY_ATOL)
    np.testing.assert_allclose(actual_cls, expected_cls, rtol = PARITY_RTOL, atol = PARITY_ATOL)

    # Keep the large classifier separate so downstream embedding models can omit it entirely.
    output.parent.mkdir(parents = True, exist_ok = True)
    with TemporaryDirectory(prefix = output.name + '_', dir = output.parent) as temporary:
        destination = Path(temporary) / 'assets'
        destination.mkdir()
        torch.save({name: tensor for name, tensor in model.state_dict().items()
                    if not name.startswith('classifier.')}, destination / 'encoder.pt')
        torch.save(model.classifier.state_dict(), destination / 'classifier.pt')
        (destination / 'vocabulary.json').write_text(json.dumps(vocabulary, ensure_ascii = True) + '\n', encoding = 'utf-8')
        np.savez(destination / 'reference.npz', **cases, expected_embedding = expected_embedding, expected_cls = expected_cls)
        evidence = {'verified': True, 'cases': 8, 'device': 'cpu', 'torch_version': str(torch.__version__),
                    'rtol': PARITY_RTOL, 'atol': PARITY_ATOL,
                    'embedding_max_absolute_error': float(np.max(np.abs(actual_embedding - expected_embedding))),
                    'classifier_max_absolute_error': float(np.max(np.abs(actual_cls - expected_cls)))}
        (destination / 'verification.json').write_text(json.dumps(evidence, indent = 2) + '\n', encoding = 'utf-8')
        destination.rename(output)
    log(f'Converted V3 weights saved to {output}; embedding error = {evidence["embedding_max_absolute_error"]:.3g}.', 'OK')


# [Main] Run conversion using the setup defaults or explicit paths
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Convert OpenAlex V3 from TensorFlow to native PyTorch.')
    parser.add_argument('--source', type = Path, default = SOURCE_PATH)
    parser.add_argument('--output', type = Path, default = OUTPUT_PATH)
    args = parser.parse_args()
    convert(args.source, args.output)

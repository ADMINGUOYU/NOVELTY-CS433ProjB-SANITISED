# file: convert_openalex_tagger_v3.py
# Export reviewed variable mappings and verify embedding parity.
# run with `python -m pretrained_models.openalex_tagger_v3.convert_openalex_tagger_v3`

from __future__ import annotations

# [SETUP] ====================================
OUTPUT_PATH = './data/openalex_tagger_v3/converted'
# A reviewed graph and reference activations are required; architecture extraction is a later task.
# ============================================

import argparse
import json
from pathlib import Path
import numpy as np
from pretrained_models.openalex_tagger_v3.model import load_original
from pretrained_models.openalex_tagger_v3.model_numpy import OpenAlexTaggerNumpy
from utility.packer import copy_paths, file_digest
from utility.logging import log


def convert(source: Path, specification: Path, vocabulary: Path, reference: Path, output: Path) -> None:
    # Export named variables one at a time into memory-mapped NumPy files.
    # Do not guess a penultimate layer or recover an architecture from weight shapes.
    if output.exists():
        raise FileExistsError(output)
    graph = json.loads(specification.read_text())
    if graph.get('format') != 'numpy_graph_v1' or not graph.get('embedding_output'):
        raise ValueError('Supply a reviewed numpy_graph_v1 graph with an embedding_output.')
    model = load_original(source)
    if not hasattr(model, 'variables'):
        raise ValueError('SavedModel has no flat variables interface; implement its release-specific extraction first.')
    variables = {variable.name: variable for variable in model.variables}
    output.mkdir(parents = True)
    graph['weights'] = {}
    for index, (name, upstream_name) in enumerate(graph.pop('source_variables').items()):
        if upstream_name not in variables:
            raise KeyError(f'Missing upstream variable: {upstream_name}')
        filename = f'weight_{index:04d}.npy'
        np.save(output / filename, variables[upstream_name].numpy(), allow_pickle = False)
        graph['weights'][name] = filename
    copy_paths([(vocabulary, output / 'vocabulary.json')])
    (output / 'model.json').write_text(json.dumps(graph, indent = 2) + '\n')
    converted = OpenAlexTaggerNumpy(output)
    with np.load(reference, allow_pickle = False) as reference_data:
        inputs = {name: reference_data[name] for name in graph['inputs']}
        expected = reference_data['expected_embedding']
        actual = converted(inputs, output = graph['embedding_output'])
        if actual.ndim != 2 or actual.shape[1] != 1024:
            raise ValueError('The embedding output must have 1024 dimensions.')
        np.testing.assert_allclose(actual, expected, rtol = 1e-4, atol = 1e-5)
    evidence = {'verified': True, 'reference_sha256': file_digest(reference),
                'model_sha256': file_digest(output / 'model.json'), 'embedding_dimension': 1024,
                'rtol': 1e-4, 'atol': 1e-5,
                'files': {path.name: file_digest(path) for path in output.iterdir() if path.is_file()}}
    (output / 'verification.json').write_text(json.dumps(evidence, indent = 2) + '\n')
    log(f'Exported and parity-checked embedding model to {output}.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Export weights using an explicitly reviewed graph specification.')
    for name in ['source', 'specification', 'vocabulary', 'reference']:
        parser.add_argument('--' + name, type = Path, required = True)
    parser.add_argument('--output', type = Path, default = OUTPUT_PATH)
    arguments = parser.parse_args()
    convert(arguments.source, arguments.specification, arguments.vocabulary, arguments.reference, arguments.output)

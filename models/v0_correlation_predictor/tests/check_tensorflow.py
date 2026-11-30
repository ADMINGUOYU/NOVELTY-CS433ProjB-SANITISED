# file: check_tensorflow.py
# Compare local TensorFlow embeddings with the original references and remote NumPy encoder.
# run with `python -m models.v0_correlation_predictor.tests.check_tensorflow`

# import for type hinting
from __future__ import annotations

# [SETUP] ====================================
ASSETS = './data/openalex_tagger_v3/converted'
DEVICE = '/GPU:0'
# ============================================

# import libraries
from pathlib import Path
import numpy as np
from models.v0_correlation_predictor.modules.encoder import Encoder
from utility.logging import log


# [Main] Verify local and remote embeddings use the same representation
if __name__ == '__main__':
    assets = Path(ASSETS)
    local = Encoder(assets, backend = 'tensorflow', device = DEVICE)
    remote = Encoder(assets)
    assert local.fingerprint == remote.fingerprint
    with np.load(assets / 'reference.npz', allow_pickle = False) as reference:
        # Sixteen rows exceed the remote graph's four-row cap and use one local TensorFlow batch.
        inputs = {name: np.tile(reference[name], (2, 1)) for name in local.graph.manifest['inputs']}
        expected = np.tile(reference['expected_embedding'], (2, 1))
        actual = local.graph(inputs)
        np.testing.assert_allclose(actual, expected, rtol = 1e-4, atol = 1e-5, equal_nan = False)
        np.testing.assert_allclose(actual, remote.graph(inputs, output = 'layer_norm_3'),
                                   rtol = 1e-4, atol = 1e-5, equal_nan = False)
    records = [{'title': 'Novelty in organisations', 'abstract': 'Strategic management and innovation.',
                'journal': 'Management Science'}, {'title': '', 'abstract': '', 'journal': None}]
    np.testing.assert_allclose(local.encode(records), remote.encode(records), rtol = 1e-4, atol = 1e-5)
    placements = sorted({weight.device for weight in local.graph.weights.values()})
    assert all(placement.upper().endswith('/DEVICE:' + DEVICE.lstrip('/').upper()) for placement in placements), placements
    log(f'TensorFlow parity passed; maximum absolute error = {np.max(np.abs(actual - expected)):.3g}; devices = {placements}.', 'OK')

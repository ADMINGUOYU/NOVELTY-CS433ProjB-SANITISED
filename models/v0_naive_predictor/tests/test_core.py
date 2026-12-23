# file: test_core.py
# Check v0 scoring and encoder behaviour
# run with `python -m models.v0_naive_predictor.tests.test_core`

# import for type hinting
from __future__ import annotations

# import libraries
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock
import numpy as np
from dataset.dataset import CSVDataset
from dataset.submissions.dataset import SubmissionDataset
from models.v0_naive_predictor.modules.encoder import Encoder
from models.v0_naive_predictor.modules.openalex_tagger_v3.numpy_graph import NumpyGraph
from models.v0_naive_predictor.network import NoveltyPredictor
from utility.database import Database

# [Class] Shared retrieval fixtures and assertions
class RetrievalTests(unittest.TestCase):

    # [Function] Create an isolated database with past, same-day and future records
    def setUp(self) -> None:
        # Create an isolated database with past, same-day and future records
        self.temporary = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary.name) / 'reference.sqlite'
        self.database = Database(self.path, chunk_size = 1)
        self.database.add_entry('old', np.array([0.8, 0.6]), '2000-01-01', secondary = np.array([1., 0.]))
        self.database.add_entry('older', np.array([1., 0.]), '1999-01-01', secondary = np.array([0., 1.]))
        self.database.add_entry('same_day', np.array([1., 0.]), '2001-01-01')
        self.database.add_entry('future', np.array([1., 0.]), '2002-01-01')
        self.database.flush()

    # [Function] Close the database before removing temporary files
    def tearDown(self) -> None:
        # Close the database before removing temporary files
        self.database.close()
        self.temporary.cleanup()

    # [Function] Check the score formula, evidence order and empty-history result
    def test_score_and_chronological_evidence(self) -> None:
        # Check the score formula, evidence order and empty-history result
        record = {'id': 'query', 'publication_date': '2001-01-01'}
        prediction, neighbours = NoveltyPredictor(self.database, top_k = 2, decay_per_year = 0).predict(record, np.array([1., 0.]))
        self.assertAlmostEqual(prediction['novelty_score'], math.exp(-1.8), places = 6)
        self.assertEqual([row['id'] for row in neighbours], ['older', 'old'])
        prediction, _ = NoveltyPredictor(self.database).predict({'id': 'q', 'publication_date': '1900-01-01'}, np.array([1., 0.]))
        self.assertEqual(prediction['novelty_score'], 1)
        self.assertEqual(prediction['status'], 'no_prior_art')

# [Class] Dataset and inference assertions
class DataAndPackingTests(unittest.TestCase):

    # [Function] Check that source labels never change the encoded text
    def test_reference_loading_and_label_independence(self) -> None:
        # Check that source labels never change the encoded text
        root = Path(__file__).resolve().parents[3]
        dataset = SubmissionDataset(root / 'data/data_reference/demo_remote.csv')
        records = list(dataset)
        self.assertEqual(len(records), len({row['Id'] for row in CSVDataset(root / 'data/data_reference/demo_remote.csv')}))
        self.assertIn('Novelty', records[0])
        self.assertEqual(records[0]['title'], records[0]['Title'])
        self.assertEqual(records[0]['abstract'], records[0]['Abstract'])
        self.assertNotIn('ReviewerAnswer', records[0])
        # Supply a test-only graph to inspect the production preprocessing path.
        encoder = Encoder.__new__(Encoder)
        encoder.dimension = 1024
        encoder.preprocessing = {'title_length': 32, 'abstract_length': 256, 'doc_type': 'Journal'}
        encoder.vocabulary = {'text': {'[UNK]': 1, '[NONE]': 2},
                              'journal': {'[UNK]': 1, '[NONE]': 2}, 'doc_type': {'Journal': 1}}
        encoder.graph = Mock(return_value = np.ones((1, 1024), dtype = np.float32))
        encoder.graph.manifest = {'embedding_output': 'embedding'}
        first = encoder.encode([records[0]])
        first_inputs = encoder.graph.call_args.args[0]
        changed = dict(records[0], Novelty = '999', ReviewerAnswer = 'very strong', publication_date = '2099-01-01')
        np.testing.assert_array_equal(first, encoder.encode([changed]))
        for name, values in first_inputs.items():
            np.testing.assert_array_equal(values, encoder.graph.call_args.args[0][name])
        self.assertAlmostEqual(float(np.linalg.norm(first)), 1.0)

    # [Function] Match the upstream handling of journal names and missing text
    def test_upstream_tokenisation(self) -> None:
        encoder = Encoder.__new__(Encoder)
        encoder.dimension = 1024
        encoder.preprocessing = {'title_length': 32, 'abstract_length': 256, 'doc_type': 'Journal'}
        encoder.vocabulary = {'text': {'[UNK]': 1, '[NONE]': 2, 'novelty': 3, 'research': 4},
                              'journal': {'[UNK]': 1, '[NONE]': 2, 'science & society': 7},
                              'doc_type': {'Journal': 3}}
        encoder.graph = Mock(return_value = np.ones((1, 1024), dtype = np.float32))
        encoder.graph.manifest = {'embedding_output': 'layer_norm_3'}
        encoder.encode([{'title': 'NOVELTY: research!', 'abstract': '', 'journal': 'Science & Society'}])
        inputs = encoder.graph.call_args.args[0]
        np.testing.assert_array_equal(inputs['paper_title_ids'][0, :4], [3, 4, 0, 0])
        np.testing.assert_array_equal(inputs['abstract_ids'][0, :3], [2, 0, 0])
        np.testing.assert_array_equal(inputs['journal_id'], [[7]])
        np.testing.assert_array_equal(inputs['doc_type_id'], [[3]])
        encoder.encode([{'title': '', 'abstract': '', 'journal': None}])
        np.testing.assert_array_equal(encoder.graph.call_args.args[0]['journal_id'], [[2]])

    # [Function] Compare NumPy inference with a small hand-calculated example
    def test_numpy_graph_known_weights(self) -> None:
        # Compare NumPy inference with a small hand-calculated example
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            np.save(root / 'weights.npy', np.array([[1., 2.], [3., 4.]], dtype = np.float32))
            graph = {'format': 'numpy_graph_v1', 'weights': {'dense': 'weights.npy'}, 'output': 'result',
                     'nodes': [{'name': 'result', 'op': 'dense', 'inputs': ['x'], 'weight': 'dense', 'activation': 'relu'}]}
            (root / 'model.json').write_text(json.dumps(graph))
            model = NumpyGraph(root)
            np.testing.assert_allclose(model({'x': np.array([[2., -1.]])}), [[0., 0.]])
            np.testing.assert_allclose(model({'x': np.array([[1., 1.]])}), [[4., 6.]])


# [Main] Run the regression checks
# Entry point
if __name__ == '__main__':
    unittest.main()

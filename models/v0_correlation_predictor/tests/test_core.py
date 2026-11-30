# file: test_core.py
# Check yearly Pearson scoring, undefined cases and descriptive label statistics
# run with `python -m models.v0_correlation_predictor.tests.test_core`

# import for type hinting
from __future__ import annotations

# import libraries
from pathlib import Path
import tempfile
import unittest
import numpy as np
from models.v0_correlation_predictor.network import AverageCorrelationPredictor
from models.v0_correlation_predictor.modules.evaluation import CorrelationStatistics
from utility.database import Database


# [Class] Regression checks against the original direct Pearson calculation
class CorrelationTests(unittest.TestCase):

    # [Function] Prepare a small corpus with boundary dates and a constant vector
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.database = Database(Path(self.temporary.name) / 'reference.sqlite', chunk_size = 1)
        self.papers = np.array([[1., 3., 2., -1.], [2., -1., 1., 4.]], dtype = np.float32)
        for index, paper in enumerate(self.papers):
            self.database.add_entry(str(index), paper, '1999-12-31')
        self.database.add_entry('constant', np.ones(4), '1999-12-31')
        self.database.add_entry('boundary', np.array([4., 2., 1., 3.]), '2000-01-01')
        self.database.add_entry('same_year', np.array([3., 1., 2., 4.]), '2000-03-01')
        self.database.flush()

    # [Function] Release the temporary database
    def tearDown(self) -> None:
        self.database.close()
        self.temporary.cleanup()

    # [Function] Match direct pairwise Pearson and exclude all same-year papers
    def test_direct_pearson_and_cutoff(self) -> None:
        predictor = AverageCorrelationPredictor(self.database, min_prior_pubs = 3)
        query = np.array([2., 1., -1., 3.])
        result = predictor.predict({'id': 'q', 'publication_date': '2000-11-29'}, query)
        expected = np.mean([np.corrcoef(paper, query)[0, 1] for paper in self.papers])
        self.assertAlmostEqual(result['average_correlation'], expected, places = 12)
        self.assertEqual(result['prior_count'], 3)
        self.assertEqual(result['valid_prior_count'], 2)
        # Individual positive scaling and offset do not change embedding Pearson correlation.
        scaled = predictor.predict({'id': 'q2', 'publication_date': '2000-01-01'}, query / np.linalg.norm(query))
        self.assertAlmostEqual(scaled['average_correlation'], expected, places = 12)
        shifted = predictor.predict({'id': 'q3', 'publication_date': '2000-12-31'}, query + 100)
        self.assertAlmostEqual(shifted['average_correlation'], expected, places = 12)
        self.assertEqual(len(predictor.references), 1)
        later = predictor.predict({'id': 'q4', 'publication_date': '2001-01-01'}, query)
        self.assertEqual(later['prior_count'], 5)

    # [Function] Preserve unavailable predictions instead of treating them as zero
    def test_unavailable_scores(self) -> None:
        predictor = AverageCorrelationPredictor(self.database, min_prior_pubs = 4)
        record = {'id': 'q', 'publication_date': '2000-07-01'}
        self.assertEqual(predictor.predict(record, self.papers[0])['status'], 'insufficient_prior_papers')
        predictor = AverageCorrelationPredictor(self.database, min_prior_pubs = 1)
        self.assertIsNone(predictor.predict(record, np.ones(4))['average_correlation'])
        self.assertEqual(predictor.predict(record, np.ones(4))['status'], 'constant_submission_embedding')
        self.assertEqual(predictor.predict({'id': 'q', 'publication_date': '1990-01-01'}, self.papers[0])['prior_count'], 0)
        with self.assertRaises(ValueError):
            predictor.predict(record, np.full(4, np.nan))
        self.database.connection.execute("DELETE FROM entries WHERE id != 'constant'")
        predictor = AverageCorrelationPredictor(self.database, min_prior_pubs = 1)
        self.assertEqual(predictor.predict(record, self.papers[0])['status'], 'constant_reference_embeddings')

    # [Function] Match signed label correlation and handle missing variance
    def test_evaluation_statistics(self) -> None:
        scores = [0.1, 0.2, 0.5, 0.9]
        labels = [5., 4., 4., 1.]
        statistics = CorrelationStatistics()
        for score, label in zip(scores, labels):
            statistics.add(score, label)
        expected = np.corrcoef(scores, labels)[0, 1]
        self.assertAlmostEqual(statistics.report()['pearson'], expected)
        self.assertAlmostEqual(statistics.report()['pearson_squared'], expected ** 2)
        self.assertEqual(CorrelationStatistics().report()['status'], 'insufficient_pairs')
        constant = CorrelationStatistics()
        for label in labels:
            constant.add(1., label)
        self.assertEqual(constant.report()['status'], 'constant_values')


# [Main] Run the regression checks
if __name__ == '__main__':
    unittest.main()

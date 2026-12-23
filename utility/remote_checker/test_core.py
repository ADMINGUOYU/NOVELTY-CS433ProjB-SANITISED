# file: test_core.py
# Check shared retrieval, datasets and packing
# run with `python -m utility.remote_checker.test_core`

# import for type hinting
from __future__ import annotations

# import libraries
import json
import math
from pathlib import Path
import tempfile
import unittest
import numpy as np
from dataset.dataset import CSVDataset
from dataset.submissions.dataset import SubmissionDataset
from dataset.openalex_dataset.process_openalex import process
from utility.database import Database
from utility.dates import date_string
from utility.packer import copy_paths, pack_run, files_by_extension, write_manifest, verify_manifest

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

    # [Function] Apply date and identifier filters before selecting neighbours
    def test_filter_before_top_k_and_exclusion(self) -> None:
        # Apply date and identifier filters before selecting neighbours
        found = self.database.query(np.array([1., 0.]), before = '2001-01-01', top_k = 1, exclude_id = 'older')
        self.assertEqual([row['id'] for row in found], ['old'])
        self.assertAlmostEqual(found[0]['value'], 0.8, places = 6)

    # [Function] Compare retrieval metrics with analytically known distances
    def test_secondary_and_distance_metrics(self) -> None:
        # Compare retrieval metrics with analytically known distances
        for metric, expected in [('euclidean', math.sqrt(0.4)), ('manhattan', 0.8)]:
            found = self.database.query(np.array([1., 0.]), before = '2001-01-01', exclude_id = 'older', metric = metric)
            self.assertAlmostEqual(found[0]['value'], expected, places = 6)
        self.assertEqual(self.database.query_by_secondary(np.array([1., 0.]), before = '2001-01-01')[0]['id'], 'old')

    # [Function] Check result isolation, cache invalidation and persistence
    def test_cache_isolation_invalidation_and_reload(self) -> None:
        # Check result isolation, cache invalidation and persistence
        options = {'before': '2001-01-01', 'top_k': 1}
        found = self.database.query(np.array([1., 0.]), **options)
        found[0]['id'] = 'mutated'
        self.assertEqual(self.database.query(np.array([1., 0.]), **options)[0]['id'], 'older')
        self.database.add_entry('aaa', np.array([1., 0.]), '1998-01-01')
        self.assertEqual(self.database.query(np.array([1., 0.]), **options)[0]['id'], 'aaa')
        self.database.flush()
        with Database(self.path, readonly = True) as reopened:
            self.assertEqual(reopened.query(np.array([1., 0.]), **options)[0]['id'], 'aaa')
            with self.assertRaises(PermissionError):
                reopened.add_entry('x', np.array([1., 0.]), '1990-01-01')

    # [Function] Reject invalid vectors and dates while retaining ISO date parsing
    def test_invalid_vectors_and_dates(self) -> None:
        # Reject invalid vectors and dates while retaining ISO date parsing
        for vector in [np.zeros(2), np.array([np.nan, 1]), np.ones(3)]:
            with self.assertRaises(ValueError):
                self.database.query(vector)
        with self.assertRaises(ValueError):
            date_string('2007-31-01')
        self.assertEqual(date_string('2007-02-01 09:12:00'), '2007-02-01')

# [Class] Dataset and inference assertions
class DataAndPackingTests(unittest.TestCase):

    # [Function] Encode repeated manuscript rows once and retain distinct reviewer ratings
    def test_combined_submission_and_review_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'combined.csv'
            header = 'Id,Date,Revision,Type,Novelty,Title,Abstract,Reviewer,ReviewerPrompt,ReviewerAnswer\n'
            prompt = '"Interestingness, innovativeness, and novelty"'
            first = f'a,2007-02-01,0,Article,5,Example,Text,r1,{prompt},weak\n'
            second = f'a,2007-02-01,0,Article,5,Example,Text,r2,{prompt},4\n'
            other = 'b,2008-02-01,0,Article,3,Other,Text,,,\n'
            path.write_text(header + first + second + first + other)
            dataset = SubmissionDataset(path)
            records, reviews = list(dataset), list(dataset.reviews())
            self.assertEqual([row['id'] for row in records], ['a', 'b'])
            self.assertEqual(records[0]['Novelty'], '5')
            self.assertEqual(records[0]['publication_date'], '2007-02-01')
            self.assertEqual([row['Novelty'] for row in reviews], [2, 4])
            self.assertEqual([row['Reviewer'] for row in reviews], ['r1', 'r2'])
            self.assertNotIn('ReviewerAnswer', records[0])
            self.assertEqual(list(dataset), records)
            path.write_text(header + first + second.replace('Example', 'Conflicting'))
            with self.assertRaisesRegex(ValueError, 'Conflicting manuscript'):
                list(SubmissionDataset(path))
            path.write_text(header + first + first.replace(',weak', ',strong'))
            with self.assertRaisesRegex(ValueError, 'Conflicting reviewer'):
                list(SubmissionDataset(path).reviews())

    # [Function] Reject missing schema/IDs and keep invalid responses out of numeric targets
    def test_combined_schema_and_invalid_reviews(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'combined.csv'
            path.write_text('Id,Date\na,2007-02-01\n')
            with self.assertRaisesRegex(ValueError, 'Missing manuscript columns'):
                list(SubmissionDataset(path))
            with self.assertRaisesRegex(ValueError, 'Missing review columns'):
                list(SubmissionDataset(path).reviews())
            path.write_text('Id,Date,Revision,Type,Novelty,Title,Abstract\n,2007-02-01,0,Article,3,Example,Text\n')
            with self.assertRaisesRegex(ValueError, 'Empty Id'):
                list(SubmissionDataset(path))
            header = 'Id,Reviewer,ReviewerPrompt,ReviewerAnswer\n'
            prompt = '"Interestingness, innovativeness, and novelty"'
            path.write_text(header + f'a,r1,{prompt},nan\na,r2,{prompt},6\na,r3,{prompt},invalid\na,r4,Other question,strong\n')
            self.assertEqual([row['Novelty'] for row in SubmissionDataset(path).reviews()], [None, None, None])

    # [Function] Deduplicate public works and retain their original fields
    def test_public_processing_retains_source(self) -> None:
        # Deduplicate public works and retain their original fields
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            work = {'id': 'W1', 'publication_date': '2000-01-01', 'display_name': 'Test',
                    'abstract_inverted_index': {'two': [1], 'one': [0]}, '_journal_code': 'MS', 'extra': 'kept'}
            (root / 'MS.jsonl').write_text(json.dumps(work) + '\n' + json.dumps(work) + '\n')
            process(root, root / 'works.csv')
            records = list(CSVDataset(root / 'works.csv'))
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]['abstract'], 'one two')
            self.assertEqual(json.loads(records[0]['source_json'])['extra'], 'kept')

    # [Function] Verify relocated assets and detect changes to packed files
    def test_packer_relocation_and_tamper_detection(self) -> None:
        # Verify relocated assets and detect changes to packed files
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'source'
            source.mkdir()
            (source / 'file.txt').write_text('portable')
            (source / 'run.sh').write_text('CORPUS=original.csv\n')
            (source / 'nested').mkdir()
            (source / 'nested/experiment.sh').write_text('VALUE=1\n')
            (source / 'folder.sh').mkdir()
            copy_paths([(source, root / 'destination')])
            editable = files_by_extension(root / 'destination', '.sh')
            self.assertEqual(editable, [Path('nested/experiment.sh'), Path('run.sh')])
            write_manifest(root / 'destination', editable_files = editable)
            copy_paths([(root / 'destination', root / 'moved')])
            (root / 'moved/run.sh').write_text('CORPUS=changed.csv\n')
            (root / 'moved/nested/experiment.sh').write_text('VALUE=2\n')
            verify_manifest(root / 'moved')
            (root / 'moved/file.txt').write_text('changed')
            with self.assertRaises(ValueError):
                verify_manifest(root / 'moved')

    # [Function] Check project layout, remapped assets and optional files
    def test_pack_run_layout_and_remapping(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project = root / 'project'
            (project / 'code').mkdir(parents = True)
            (project / 'code/module.py').write_text('value = 1\n')
            (project / 'files.txt').write_text('  # Comment\n\ncode/module.py\n')
            external = root / 'external.bin'
            external.write_bytes(b'asset')
            run = root / 'copied run'
            pack_run(run, 'files.txt', project_root = project,
                     remap = {'data/weights.bin': external}, optional_files = ['wheelhouse'])
            self.assertEqual((run / 'code/module.py').read_text(), 'value = 1\n')
            self.assertEqual((run / 'data/weights.bin').read_bytes(), b'asset')
            self.assertFalse((run / 'wheelhouse').exists())
            pack_run(root / 'flat', ['code/module.py'], project_root = project, preserve_paths = False)
            self.assertTrue((root / 'flat/module.py').is_file())

    # [Function] Reject invalid layouts before any files are copied
    def test_pack_run_invalid_layout(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ['a', 'b']:
                (root / name).mkdir()
                (root / name / 'same.txt').write_text(name)
            run = root / 'run'
            with self.assertRaisesRegex(ValueError, 'Overlapping'):
                pack_run(run, ['a/same.txt', 'b/same.txt'], project_root = root, preserve_paths = False)
            self.assertFalse(run.exists())
            with self.assertRaises(ValueError):
                pack_run(run, [], project_root = root, remap = {'../escape.txt': root / 'a/same.txt'})
            with self.assertRaises(ValueError):
                pack_run(run, ['../outside'], project_root = root)
            with self.assertRaises(FileNotFoundError):
                pack_run(run, ['a/same.txt', 'missing'], project_root = root)
            self.assertFalse(run.exists())


# [Main] Run the regression checks
# Entry point
if __name__ == '__main__':
    unittest.main()

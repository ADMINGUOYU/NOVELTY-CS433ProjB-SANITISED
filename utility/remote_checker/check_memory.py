# file: check_memory.py
# Exercise chunked 1024-dimensional retrieval on a synthetic corpus under a 2 GiB cap
# run with `OPENBLAS_NUM_THREADS=1 python -m utility.remote_checker.check_memory`
# TODO: of needed, make that hard-coded 2GiB cap. configurable

# import for type hinting
from __future__ import annotations

# import libraries
import json
from pathlib import Path
import tempfile
import numpy as np
import resource
from utility.database import Database


# [Main] Measure shared database retrieval under the remote memory cap
# Entry point
if __name__ == '__main__':
    # Apply the Linux address-space cap without importing a model runtime.
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    cap = 2 * 1024 ** 3
    resource.setrlimit(resource.RLIMIT_AS, (cap if hard == resource.RLIM_INFINITY else min(cap, hard), hard))
    # Use repeatable synthetic vectors and a disposable database
    rng = np.random.default_rng(42)
    with tempfile.TemporaryDirectory(prefix = 'novelty_memory_') as temporary:
        path = Path(temporary) / 'database.sqlite'
        with Database(path, chunk_size = 128) as database:
            # Generate rows individually so the test checks the streaming path, not a dense allocation.
            for index in range(20000):
                vector = rng.normal(size = 1024).astype(np.float32)
                database.add_entry(str(index), vector, '2000-01-01')
                if index % 256 == 0:
                    database.flush()
            result = database.query(vector, top_k = 10, before = '2001-01-01')
            assert len(result) == 10 and result[0]['id'] == '19999'
            assert abs(result[0]['value'] - 1) < 1e-5
        # Report Linux peak resident memory in MiB
        report = {'passed': True, 'rows': 20000, 'dimensions': 1024, 'chunk_size': 128,
                  'address_space_limit_gib': 2, 'scope': 'Synthetic database only; converted tagger not supplied.',
                  'peak_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
        assert report['peak_rss_mib'] < 2048
        print(json.dumps(report, indent = 2))

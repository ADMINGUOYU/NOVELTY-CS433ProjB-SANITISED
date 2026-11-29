# file: database.py
# Bounded-memory primary/secondary embedding storage and CPU retrieval
# with `publication date` baked-in
# [Template] Extensible

# import for type hinting
from __future__ import annotations

# import libraries
import copy
import hashlib
import json
import sqlite3
from collections import OrderedDict
from pathlib import Path
from typing import Any
import numpy as np
from utility.dates import date_string


# [Class] Database - disk-backed primary/secondary vector retrieval database
class Database:

    """
    Disk-backed primary/secondary vector retrieval database
    """

    def __init__(self,
                 path: str | Path,
                 readonly: bool = False,
                 chunk_size: int = 256,
                 cache_size: int = 32
        ) -> None:
        # register parameters
        self.path = Path(path).resolve()
        self.readonly = readonly
        if chunk_size < 1 or cache_size < 0:
            raise ValueError('Invalid chunk or cache size.')
        self.chunk_size = chunk_size
        self.cache_size = cache_size
        self.cache: OrderedDict = OrderedDict()

        # connect to SQLite database
        if readonly:
            self.connection = sqlite3.connect(self.path.as_uri() + '?mode=ro', uri = True)
        else:
            self.path.parent.mkdir(parents = True, exist_ok = True)
            self.connection = sqlite3.connect(str(self.path))
            # create tables if necessary
            self.connection.executescript(
                'CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);'
                'CREATE TABLE IF NOT EXISTS entries (id TEXT PRIMARY KEY, publication_date TEXT NOT NULL, '
                'primary_vector BLOB NOT NULL, secondary_vector BLOB, attributes TEXT NOT NULL);'
                'CREATE INDEX IF NOT EXISTS entry_date ON entries(publication_date);')
            self.connection.commit()
        # SQLite and vector batches have explicit bounds; no full-corpus matrix is cached.
        self.connection.execute('PRAGMA cache_size = -8192')
        self.connection.execute('PRAGMA temp_store = FILE')

    # [Database] get total number of entries in the database
    def __len__(self) -> int:
        return self.connection.execute('SELECT COUNT(*) FROM entries').fetchone()[0]

    # [Database] set metadata key-value pair
    def set_metadata(self, key: str, value: Any) -> None:
        if self.readonly:
            raise PermissionError('Database is read-only.')
        self.connection.execute('INSERT OR REPLACE INTO meta VALUES (?, ?)', (key, json.dumps(value)))

    # [Database] get metadata value by key
    def get_metadata(self, key: str, default: Any = None) -> Any:
        found = self.connection.execute('SELECT value FROM meta WHERE key = ?', (key,)).fetchone()
        return json.loads(found[0]) if found else default

    # [Database] add entry with primary/secondary embeddings and metadata
    def add_entry(self,
                  identifier: str,
                  primary: np.ndarray,
                  publication_date: str,
                  secondary: np.ndarray | None = None,
                  attributes: dict | None = None
        ) -> None:
        # Check both vector spaces independently and retain caller-owned artefact metadata as JSON
        if self.readonly:
            raise PermissionError('Database is read-only.')
        if not str(identifier).strip():
            raise ValueError('An entry identifier is required.')
        
        # for each embedding, check that it is a finite,
        # non-zero vector and store its dimension
        vectors = []
        dimensions = {}
        for name, vector in [('primary', primary), ('secondary', secondary)]:
            if vector is None:
                if name == 'primary':
                    raise ValueError('A primary embedding is required.')
                vectors.append(None)
                continue
            array = np.asarray(vector, dtype = '<f4')
            if array.ndim != 1 or not array.size or not np.isfinite(array).all() or np.linalg.norm(array) == 0:
                raise ValueError(f'{name} embedding must be a finite, non-zero vector.')
            expected = self.get_metadata(name + '_dimension')
            if expected is not None and array.size != expected:
                raise ValueError(f'{name} dimension mismatch: {array.size} versus {expected}.')
            dimensions[name] = array.size
            vectors.append(array.tobytes())

        # fetch the publication date
        when = date_string(publication_date)
        # store the entry in the database
        payload = json.dumps(attributes or {}, allow_nan = False)
        self.connection.execute('INSERT INTO entries VALUES (?, ?, ?, ?, ?)',
                                (str(identifier), when, vectors[0], vectors[1], payload))
        # store the embedding dimensions in the metadata table
        for name, dimension in dimensions.items():
            self.set_metadata(name + '_dimension', dimension)
        # clear the cache to avoid stale results
        self.clear_cache()

    # [Database] get entry by identifier
    def get_entry(self, identifier: str) -> dict | None:
        row = self.connection.execute('SELECT * FROM entries WHERE id = ?', (str(identifier),)).fetchone()
        if row is None:
            return None
        return {'id': row[0], 'publication_date': row[1],
                'primary': np.frombuffer(row[2], dtype = '<f4').copy(),
                'secondary': np.frombuffer(row[3], dtype = '<f4').copy() if row[3] else None,
                'attributes': json.loads(row[4])}

    # [Database] query entries by embedding vector
    # NOTE: allows different retrieval metrics
    def query(self,
              embedding: np.ndarray,
              top_k: int = 20,
              before: str | None = None,
              metric: str = 'cosine',
              key: str = 'primary',
              exclude_id: str = ''
        ) -> list[dict]:
        # Date filtering happens before top-k selection; ties use a stable identifier order.
        if key not in ('primary', 'secondary') or metric not in ('cosine', 'manhattan', 'euclidean'):
            raise ValueError('Unsupported embedding key or metric.')
        if not 1 <= top_k <= 10000:
            raise ValueError('top_k must be between 1 and 10000.')
        vector = np.asarray(embedding, dtype = '<f4')
        expected = self.get_metadata(key + '_dimension')
        if vector.ndim != 1 or not np.isfinite(vector).all() or np.linalg.norm(vector) == 0:
            raise ValueError('Query must be a finite, non-zero vector.')
        if before is not None:
            date_string(before)
        if expected is None:
            return []
        if vector.size != expected:
            raise ValueError('Query dimension does not match the database.')
        cutoff = date_string(before) if before else None

        # compute a cache key for the query and check if it is already cached
        cache_key = (hashlib.sha256(vector.tobytes()).hexdigest(), key, metric, top_k, cutoff, exclude_id)
        if cache_key in self.cache:
            self.cache.move_to_end(cache_key)
            return copy.deepcopy(self.cache[cache_key])
        
        # query the database for all entries with a non-null
        # embedding in the requested space
        column = key + '_vector'
        sql = f'SELECT id, publication_date, {column} FROM entries WHERE {column} IS NOT NULL AND id != ?'
        parameters = [str(exclude_id)]
        if cutoff:
            sql += ' AND publication_date < ?'
            parameters.append(cutoff)
        cursor = self.connection.execute(sql, parameters)

        # compute distances in batches to avoid memory blowup;
        # keep the best top_k results
        best = []
        while True:
            rows = cursor.fetchmany(self.chunk_size)
            if not rows:
                break
            matrix = np.stack([np.frombuffer(row[2], dtype = '<f4') for row in rows])
            if metric == 'cosine':
                values = np.clip((matrix @ vector) / (np.linalg.norm(matrix, axis = 1) * np.linalg.norm(vector)), -1, 1)
                distances = 1 - values
            elif metric == 'manhattan':
                distances = np.abs(matrix - vector).sum(axis = 1)
                values = distances
            else:
                distances = np.linalg.norm(matrix - vector, axis = 1)
                values = distances
            best.extend((float(distances[i]), row[0], row[1], float(values[i])) for i, row in enumerate(rows))
            best.sort(key = lambda item: (item[0], item[1]))
            del best[top_k:]

        # construct the result set with attributes and cache if requested
        result = []
        for distance, identifier, when, value in best:
            attributes = self.connection.execute('SELECT attributes FROM entries WHERE id = ?', (identifier,)).fetchone()
            result.append({'id': identifier, 'publication_date': when, 'metric': metric,
                           'value': value, 'distance': distance, 'attributes': json.loads(attributes[0])})
        if self.cache_size:
            self.cache[cache_key] = copy.deepcopy(result)
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last = False)
        return result

    # [Database] query entries by primary embedding vector
    def query_by_primary(self, embedding: np.ndarray, **options) -> list[dict]:
        return self.query(embedding, key = 'primary', **options)

    # [Database] query entries by secondary embedding vector
    def query_by_secondary(self, embedding: np.ndarray, **options) -> list[dict]:
        return self.query(embedding, key = 'secondary', **options)

    # [Database] clear the query cache
    def clear_cache(self) -> None:
        self.cache.clear()

    # [Database] flush changes to disk
    def flush(self) -> None:
        self.connection.commit()

    # [Database] close the database connection
    def close(self) -> None:
        self.connection.close()

    # [Database] Context manager support for `with` statement
    def __enter__(self) -> Database:
        return self

    # [Database] Context manager support for `with` statement
    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if not self.readonly:
            self.connection.rollback() if exc_type else self.connection.commit()
        self.close()

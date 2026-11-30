# file: encoder.py
# OpenAlex tagger adapter for normalised manuscript embeddings

# import for type hinting
from __future__ import annotations

# import libraries
import hashlib
import json
import re
from pathlib import Path
import numpy as np
from utility.packer import file_digest


# [Class] Encoder
class Encoder:
    # [Function] Initialise model state
    def __init__(self,
                 assets: str | Path,
                 backend: str = 'numpy',
                 device: str = '/GPU:0' # not read if backend is 'numpy'
        ) -> None:

        # Assets -> model files
        self.assets = Path(assets)
        # Validate converted assets before loading the inference graph
        evidence = json.loads((self.assets / 'verification.json').read_text())
        if evidence.get('verified') is not True or evidence.get('embedding_dimension') != 1024:
            raise ValueError('Tagger weights require an upstream embedding parity check.')
        required_files = {'model.json', 'vocabulary.json'}
        model_manifest = json.loads((self.assets / 'model.json').read_text())
        required_files.update(model_manifest['weights'].values())
        if not required_files.issubset(evidence['files']):
            raise ValueError('Verification must cover the graph, vocabulary and every weight file.')
        for name, digest in evidence['files'].items():
            candidate = (self.assets / name).resolve()
            if self.assets.resolve() not in candidate.parents or file_digest(candidate) != digest:
                raise ValueError('Converted tagger asset verification failed.')
        
        # Import TensorFlow if chosen
        if backend == 'tensorflow':
            from models.v0_correlation_predictor.modules.openalex_tagger_v3.tensorflow_graph import TensorFlowGraph
            self.graph = TensorFlowGraph(self.assets, device = device)
        elif backend == 'numpy':
            from models.v0_correlation_predictor.modules.openalex_tagger_v3.numpy_graph import NumpyGraph
            self.graph = NumpyGraph(self.assets)
        else:
            raise ValueError(f'Unknown encoder backend: {backend}')
        
        self.vocabulary = json.loads((self.assets / 'vocabulary.json').read_text())
        self.preprocessing = self.graph.manifest['preprocessing']
        self.dimension = 1024
        # Fingerprint the complete asset folder, without absolute paths or machine-specific state.
        digest = hashlib.sha256(b'openalex_numpy')
        for path in sorted(self.assets.rglob('*')):
            if path.is_file():
                digest.update(str(path.relative_to(self.assets)).encode())
                digest.update(file_digest(path).encode())
        self.fingerprint = digest.hexdigest()

    # [Function] Tokenise records and normalise embeddings
    def encode(self, records: list[dict]) -> np.ndarray:
        # Only title, abstract and the explicit journal field reach the encoder; no scores/reviews/dates.
        inputs = {}
        for field, tensor, length_key in [('title', 'paper_title_ids', 'title_length'),
                                          ('abstract', 'abstract_ids', 'abstract_length')]:
            length = int(self.preprocessing[length_key])
            vocab = self.vocabulary['text']
            ids = np.zeros((len(records), length), dtype = np.int64)
            for row, record in enumerate(records):
                cleaned = re.sub(r'[^a-zA-Z0-9 ]+', ' ', record[field].lower())
                tokens = cleaned.split()
                encoded = [vocab.get(token, vocab.get('[UNK]', 1)) for token in tokens[:length]]
                if not encoded:
                    encoded = [vocab.get('[NONE]', 2)]
                ids[row, :len(encoded)] = encoded
            inputs[tensor] = ids
        # Encode categorical inputs using the exported vocabularies
        for field, tensor in [('journal', 'journal_id'), ('doc_type', 'doc_type_id')]:
            vocab = self.vocabulary[field]
            values = []
            for record in records:
                # Upstream lowercases journal names without removing punctuation
                value = (record.get('journal') or '').lower() if field == 'journal' else self.preprocessing['doc_type']
                values.append(vocab.get(value, vocab.get('[UNK]', 1)) if value else vocab.get('[NONE]', 2))
            inputs[tensor] = np.asarray(values, dtype = np.int64)[:, None]
        output = self.graph(inputs, output = self.graph.manifest['embedding_output'])
        if output.shape != (len(records), self.dimension) or not np.isfinite(output).all():
            raise ValueError('Encoder returned an invalid embedding matrix.')
        # Normalise each embedding for cosine retrieval
        norms = np.linalg.norm(output, axis = 1, keepdims = True)
        if np.any(norms == 0):
            raise ValueError('Empty/zero embedding: provide usable title or abstract text.')
        return output / norms

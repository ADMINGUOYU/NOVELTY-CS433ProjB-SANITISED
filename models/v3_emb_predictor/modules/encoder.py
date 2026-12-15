# file: encoder.py
# OpenAlex Tagger V3
# OR
# Sentence Transformers encoder
# This module encodes inputs (paper/journal) to produce embeddings

# for type hinting
from __future__ import annotations

# import libraries
import re
import json
from pathlib import Path
import numpy as np
import torch


# [Class] Encoder - give both encoders one interface and text-only inputs
class Encoder:

    def __init__(
            self,
            name: str,            # encoder name: openalex_tagger_v3 or sentence_transformers
            assets: str | Path,   # path to encoder assets OR sentence_transformers model name (e.g., 'sentence-transformers/all-mpnet-base-v2')
            device: str = 'cpu',  # device to run the encoder on (cpu or cuda)
            cache: str | Path | None = None  # 'sentence_transformers' (ONLY) cache directory
    ) -> None:
        
        self.name = name
        self.assets = Path(assets)
        self.device = device

        if name == 'openalex_tagger_v3':
            # Use the already verified Torch conversion, with no TensorFlow dependency at runtime.
            from pretrained_models.openalex_tagger_v3.model_torch import OpenAlexTagger
            verification = json.loads((self.assets / 'verification.json').read_text())
            if verification.get('verified') is not True:
                raise ValueError('OpenAlex Tagger Torch assets have not passed conversion verification.')
            self.model = OpenAlexTagger.from_pretrained(self.assets, device = device).requires_grad_(False)
            self.dimension = 1024

        elif name == 'sentence_transformers':
            # Load the packed local snapshot so remote runs do not need Hugging Face access.
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(str(self.assets), device = device, cache_folder = str(cache) if cache else None)
            self.model.eval()
            self.dimension = int(self.model.get_sentence_embedding_dimension())
            
        else:
            raise ValueError('Encoder must be openalex_tagger_v3 or sentence_transformers.')

    # Encodes: 
    # The same title and abstract fields form the input in the public dictionary and private submissions
    def encode(self, records: list[dict]) -> np.ndarray:

        # Sentence Transformers expects a list of strings, each containing the title and abstract concatenated together
        if self.name == 'sentence_transformers':
            texts = []
            for row in records:
                title = row.get('title') if isinstance(row.get('title'), str) else ''
                abstract = row.get('abstract') if isinstance(row.get('abstract'), str) else ''
                title = re.sub(r'\s+', ' ', title).strip()
                abstract = re.sub(r'\s+', ' ', abstract).strip()
                texts.append(f'{title}. {abstract}')
            vectors = self.model.encode(texts, convert_to_numpy = True, normalize_embeddings = False,
                                        show_progress_bar = False, batch_size = max(1, min(32, len(texts))))

        # OpenAlex Tagger V3 expects a list of dicts with title, abstract, journal, and doc_type fields
        else:
            inputs = []
            for row in records:
                inputs.append({'title': row.get('title', ''), 'abstract': row.get('abstract', ''),
                               'journal': '', 'doc_type': 'Journal'})
            with torch.inference_mode():
                vectors = self.model(self.model.tokenise(inputs)).cpu().numpy()

        # Gather the vector encoded to return
        vectors = np.asarray(vectors, dtype = np.float32)
        if vectors.shape != (len(records), self.dimension) or not np.isfinite(vectors).all():
            raise ValueError('Encoder returned invalid embedding values or dimensions.')
        if np.any(np.linalg.norm(vectors, axis = 1) == 0):
            raise ValueError('Encoder returned a zero embedding.')
        return vectors

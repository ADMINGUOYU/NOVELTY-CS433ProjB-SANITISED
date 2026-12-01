# file: encoder.py
# Shared frozen PyTorch encoder for local NLP baselines and experiments

from __future__ import annotations

# import libraries
from pathlib import Path
import numpy as np
import torch
from models.novelty_nlp.modules.openalex_tagger_v3.model import OpenAlexTagger


# [Class] Encoder - preserve the original baseline's fixed document-type input
class Encoder:

    def __init__(self, assets: str | Path, device: str = 'cuda', doc_type: str = 'Journal') -> None:
        self.model = OpenAlexTagger.from_pretrained(assets, device = device).requires_grad_(False)
        self.doc_type = doc_type
        self.dimension = 1024

    def encode(self, records: list[dict]) -> np.ndarray:
        # Only title, abstract and venue enter the encoder; ratings and review text never do.
        inputs = [{'title': row['title'], 'abstract': row['abstract'], 'journal': row['journal'],
                   'doc_type': self.doc_type} for row in records]
        if not inputs:
            return np.empty((0, self.dimension), dtype = np.float32)
        with torch.inference_mode():
            vectors = self.model(self.model.tokenise(inputs)).cpu().numpy()
        if not np.isfinite(vectors).all():
            raise ValueError('The encoder produced non-finite embeddings.')
        return vectors

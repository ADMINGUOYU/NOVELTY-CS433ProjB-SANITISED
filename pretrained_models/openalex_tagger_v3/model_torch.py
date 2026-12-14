# file: model_torch.py
# PyTorch implementation of the OpenAlex V3 inference architecture

from __future__ import annotations

# [SETUP] ====================================
# Converted assets and the fixed upstream architecture
WEIGHTS_PATH = './data/openalex_tagger_v3/converted_torch'
TITLE_LENGTH = 32
ABSTRACT_LENGTH = 256
HIDDEN_DIMENSION = 64
ENCODER_LAYERS = 4
ATTENTION_HEADS = 6
KEY_DIMENSION = 10
FEEDFORWARD_DIMENSION = 1024
EMBEDDING_DIMENSION = 1024
CONCEPT_COUNT = 65027
NORMALISATION_EPSILON = 1e-6
VOCABULARY_ROWS = {'text': 282999, 'journal': 44964, 'doc_type': 9}
# Preserve the existing pipeline's default; callers can explicitly supply another upstream type.
DOC_TYPE = 'Journal'
# ============================================

# import libraries
import json
from pathlib import Path
import re
import torch
from torch import nn, Tensor


# [Class] Attention - Keras uses six 10-dimensional heads with a 64-dimensional input
class Attention(nn.Module):

    def __init__(self) -> None:
        super().__init__()
        for name in ('query', 'key', 'value'):
            setattr(self, name, nn.Linear(HIDDEN_DIMENSION, ATTENTION_HEADS * KEY_DIMENSION))
        self.output = nn.Linear(ATTENTION_HEADS * KEY_DIMENSION, HIDDEN_DIMENSION)

    def forward(self, x: Tensor) -> Tensor:
        # Padding participates in attention in the original model; do not introduce a mask.
        shape = (*x.shape[:2], ATTENTION_HEADS, KEY_DIMENSION)
        query = self.query(x).reshape(shape).transpose(1, 2) * (KEY_DIMENSION ** -0.5)
        key = self.key(x).reshape(shape).transpose(1, 2)
        value = self.value(x).reshape(shape).transpose(1, 2)
        scores = torch.softmax(query @ key.transpose(-1, -2), dim = -1)
        attended = (scores @ value).transpose(1, 2).reshape(*x.shape[:2], -1)
        return self.output(attended)


# [Class] EncoderLayer - attention and feedforward residual blocks
class EncoderLayer(nn.Module):

    def __init__(self) -> None:
        super().__init__()
        self.attention = Attention()
        self.att_norm = nn.LayerNorm(HIDDEN_DIMENSION, eps = NORMALISATION_EPSILON)
        self.ffn_in = nn.Linear(HIDDEN_DIMENSION, FEEDFORWARD_DIMENSION)
        self.ffn_out = nn.Linear(FEEDFORWARD_DIMENSION, HIDDEN_DIMENSION)
        self.ffn_norm = nn.LayerNorm(HIDDEN_DIMENSION, eps = NORMALISATION_EPSILON)

    def forward(self, x: Tensor) -> Tensor:
        x = self.att_norm(x + self.attention(x))
        return self.ffn_norm(x + self.ffn_out(torch.relu(self.ffn_in(x))))


# [Class] OpenAlexTagger - differentiable embeddings with an optional concept classifier
class OpenAlexTagger(nn.Module):

    """
    Return the 1024-dimensional layer_norm_3 embedding by default, without L2 normalisation.
    """

    def __init__(self, include_classifier: bool = False) -> None:
        super().__init__()
        self.text_embedding = nn.Embedding(VOCABULARY_ROWS['text'], HIDDEN_DIMENSION)
        self.journal_embedding = nn.Embedding(VOCABULARY_ROWS['journal'], HIDDEN_DIMENSION)
        self.doc_type_embedding = nn.Embedding(VOCABULARY_ROWS['doc_type'], HIDDEN_DIMENSION)
        for branch, length in (('title', TITLE_LENGTH), ('abstract', ABSTRACT_LENGTH)):
            # Positions are exported exactly from TensorFlow, rather than regenerated.
            setattr(self, branch + '_positions', nn.Parameter(torch.zeros(length, HIDDEN_DIMENSION)))
            setattr(self, branch + '_encoders', nn.ModuleList([EncoderLayer() for _ in range(ENCODER_LAYERS)]))
        for index, (width_in, width_out) in enumerate(((64, 2048), (2048, 1024), (1024, 1024)), start = 1):
            setattr(self, f'dense_{index}', nn.Linear(width_in, width_out))
            setattr(self, f'layer_norm_{index}', nn.LayerNorm(width_out, eps = NORMALISATION_EPSILON))
        self.classifier = nn.Linear(EMBEDDING_DIMENSION, CONCEPT_COUNT) if include_classifier else None
        self.vocabulary = {}

    @classmethod
    def from_pretrained(cls, directory: str | Path = WEIGHTS_PATH, device: str = 'cpu',
                        include_classifier: bool = False) -> OpenAlexTagger:
        """
        Load converted weights without importing TensorFlow or allocating an unused classifier.
        """
        directory = Path(directory)
        model = cls(include_classifier = include_classifier)
        state = torch.load(directory / 'encoder.pt', map_location = 'cpu', weights_only = True)
        if include_classifier:
            classifier = torch.load(directory / 'classifier.pt', map_location = 'cpu', weights_only = True)
            state.update({'classifier.' + key: value for key, value in classifier.items()})
        model.load_state_dict(state, strict = True)
        model.vocabulary = json.loads((directory / 'vocabulary.json').read_text(encoding = 'utf-8'))
        return model.to(device).eval()

    def tokenise(self, records: list[dict]) -> dict[str, Tensor]:
        """
        Encode title, abstract, journal and document type using the original vocabulary rules.
        """
        if not self.vocabulary:
            raise ValueError('Load converted vocabularies with from_pretrained before tokenising text.')
        device = self.text_embedding.weight.device
        inputs = {}
        for field, name, length in (('title', 'paper_title_ids', TITLE_LENGTH),
                                     ('abstract', 'abstract_ids', ABSTRACT_LENGTH)):
            values = torch.zeros((len(records), length), dtype = torch.long, device = device)
            for index, record in enumerate(records):
                tokens = re.sub(r'[^a-zA-Z0-9 ]+', ' ', (record.get(field) or '').lower()).split()[:length]
                ids = [self.vocabulary['text'].get(token, 1) for token in tokens] or [2]
                values[index, :len(ids)] = torch.tensor(ids, dtype = torch.long, device = device)
            inputs[name] = values
        for field, name in (('journal', 'journal_id'), ('doc_type', 'doc_type_id')):
            ids = []
            for record in records:
                value = (record.get(field) or '').lower() if field == 'journal' else record.get(field, DOC_TYPE)
                ids.append(self.vocabulary[field].get(value, 1) if value else 2)
            inputs[name] = torch.tensor(ids, dtype = torch.long, device = device).reshape(-1, 1)
        return inputs

    def forward(self, inputs: dict[str, Tensor], output: str = 'embedding') -> Tensor:
        # Keep normal autograd behaviour so downstream networks and optional fine-tuning work.
        if output not in ('embedding', 'probabilities'):
            raise ValueError('Output must be embedding or probabilities.')
        if output == 'probabilities' and self.classifier is None:
            raise ValueError('Load with include_classifier = True for concept probabilities.')
        lengths = {'paper_title_ids': TITLE_LENGTH, 'abstract_ids': ABSTRACT_LENGTH, 'journal_id': 1, 'doc_type_id': 1}
        batch_size = inputs['paper_title_ids'].shape[0]
        for name, length in lengths.items():
            if inputs[name].dtype != torch.long or tuple(inputs[name].shape) != (batch_size, length):
                raise ValueError(f'{name} must be an int64 tensor with shape (batch, {length}).')
        title_raw = self.text_embedding(inputs['paper_title_ids'])
        abstract_raw = self.text_embedding(inputs['abstract_ids'])
        encoded = []
        for branch, raw in (('title', title_raw), ('abstract', abstract_raw)):
            x = raw + getattr(self, branch + '_positions')
            for layer in getattr(self, branch + '_encoders'):
                x = layer(x)
            encoded.append(x)
        x = torch.cat([self.doc_type_embedding(inputs['doc_type_id']),
                       self.journal_embedding(inputs['journal_id']), *encoded, title_raw, abstract_raw], dim = 1)
        x = self.layer_norm_1(torch.relu(self.dense_1(x)))
        x = self.layer_norm_2(torch.relu(self.dense_2(x)))
        x = self.layer_norm_3(torch.relu(self.dense_3(x.mean(dim = 1))))
        return torch.sigmoid(self.classifier(x)) if output == 'probabilities' else x

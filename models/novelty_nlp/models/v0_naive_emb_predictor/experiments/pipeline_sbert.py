# file: pipeline_sbert.py
# Build a SBERT dictionary, retrieve context and evaluate ridge and LSTM
# run with `python -m models.novelty_nlp.models.v0_naive_emb_predictor.experiments.pipeline_sbert`

from __future__ import annotations

# [SETUP] ====================================
# Source datasets, weight cache and output locations
SUBMISSIONS = './data/novelty_nlp/peerread/submissions.csv'
CORPUS = './data/novelty_nlp/openalex_dataset/works.csv'
CACHE_ROOT = './data/novelty_nlp/cache'
RESULTS_ROOT = './results'

# Frozen Sentence Transformers encoder, including its saved pooling and normalisation modules
MODEL_ID = 'sentence-transformers/all-mpnet-base-v2'
MODEL_REVISION = 'main'
MAX_LENGTH = 384
DEVICE = 'cuda'
BATCH_SIZE = 8

# Dictionary retrieval and matched downstream evaluation
TOP_K = 10
DATE_POLICY = 'venue_year_start'
CHUNK_SIZE = 256
RECURRENT = 'lstm'
HIDDEN = 16
DROPOUT = 0.2
EPOCHS = 150
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.01

# Fixed matched-fold comparison; preprocessing fits training data only
FOLDS = 5
REPEATS = 3
SEED = 433
COMPONENTS = 32
RIDGE_ALPHA = 100.0
# ============================================

# import libraries; configure caches before importing Hugging Face or Torch
import argparse
import os
import re
from pathlib import Path
import numpy as np
from utility.logging import log


# [Class] Frozen encoder shared by dictionary papers and submissions
class SbertEncoder:
    """
    Apply the same title-and-abstract recipe to dictionary papers and submissions.
    """

    def __init__(self, model, batch_size: int) -> None:
        self.model = model.eval().requires_grad_(False)
        self.batch_size = batch_size
        self.dimension = int(model.get_sentence_embedding_dimension())

    def encode(self, records: list[dict]) -> np.ndarray:
        if not records:
            return np.empty((0, self.dimension), dtype = np.float32)
        # Match v5: text only, without dates, journal metadata or reviewer ratings.
        texts = []
        for row in records:
            title = row.get('title') if isinstance(row.get('title'), str) else ''
            abstract = row.get('abstract') if isinstance(row.get('abstract'), str) else ''
            title = re.sub(r'\s+', ' ', title).strip()
            abstract = re.sub(r'\s+', ' ', abstract).strip()
            texts.append(f'{title}. {abstract}')
        vectors = self.model.encode(texts, batch_size = self.batch_size, convert_to_numpy = True,
                                    normalize_embeddings = False, show_progress_bar = False)
        vectors = np.asarray(vectors, dtype = np.float32)
        if vectors.shape != (len(records), self.dimension) or not np.isfinite(vectors).all():
            raise ValueError('SBERT returned invalid embedding values or dimensions.')
        if np.any(np.linalg.norm(vectors, axis = 1) == 0):
            raise ValueError('SBERT returned a zero embedding.')
        return vectors


# [Function] Replace the encoder from dictionary construction through downstream regression
def run(args: argparse.Namespace) -> Path:
    if not 1 <= args.max_length <= 512:
        raise ValueError('Token length must be between 1 and 512.')
    cache = args.cache_root.resolve()
    locations = {'HF_HOME': cache / 'huggingface', 'HF_HUB_CACHE': cache / 'huggingface/hub',
                 'HUGGINGFACE_HUB_CACHE': cache / 'huggingface/hub',
                 'HF_ASSETS_CACHE': cache / 'huggingface/assets', 'HF_XET_CACHE': cache / 'huggingface/xet',
                 'HF_DATASETS_CACHE': cache / 'huggingface/datasets',
                 'TRANSFORMERS_CACHE': cache / 'huggingface/hub', 'TORCH_HOME': cache / 'torch',
                 'TORCHINDUCTOR_CACHE_DIR': cache / 'torch/inductor', 'TRITON_CACHE_DIR': cache / 'triton',
                 'XDG_CACHE_HOME': cache / 'xdg'}
    for name, path in locations.items():
        path.mkdir(parents = True, exist_ok = True)
        os.environ[name] = str(path)
    os.environ['SENTENCE_TRANSFORMERS_HOME'] = str(locations['HF_HUB_CACHE'])
    import sentence_transformers
    import transformers
    import huggingface_hub
    from huggingface_hub import HfApi, snapshot_download
    from sentence_transformers import SentenceTransformer
    from models.novelty_nlp.models.v0_naive_emb_predictor.pipeline import run as run_pipeline

    # Pin the resolved weights and record the exact encoding recipe with the dictionary.
    model_sha = HfApi().model_info(args.model_id, revision = args.model_revision).sha
    model_path = snapshot_download(args.model_id, revision = model_sha, cache_dir = str(locations['HF_HUB_CACHE']),
                                   allow_patterns = ['*.json', '*.txt', '*.safetensors', '*.bin', '*.model', 'README.md', 'LICENSE*'])
    # Load the full Sentence Transformers graph rather than a bare transformer CLS output.
    model = SentenceTransformer(str(model_path), device = args.device,
                                cache_folder = str(locations['HF_HUB_CACHE']), local_files_only = True)
    if args.max_length > model.max_seq_length:
        raise ValueError(f'Token length exceeds the saved SBERT limit of {model.max_seq_length}.')
    model.max_seq_length = args.max_length
    encoder = SbertEncoder(model, args.batch_size)
    provenance = {'encoder_variant': 'Sentence Transformers', 'model_id': args.model_id,
                  'model_commit': model_sha, 'dimension': encoder.dimension, 'max_length': args.max_length,
                  'pooling': 'Saved Sentence Transformers modules, including pooling and normalisation',
                  'text_recipe': 'whitespace-normalised title + period + abstract',
                  'sentence_transformers_version': sentence_transformers.__version__,
                  'transformers_version': transformers.__version__, 'huggingface_hub_version': huggingface_hub.__version__}
    log(f'Building the dictionary and encoding submissions with SBERT; then evaluating ridge and {args.recurrent.upper()}.')
    return run_pipeline(args, encoder = encoder, encoder_provenance = provenance, experiment = 'sbert', recurrent = args.recurrent)


# [Main] One launch builds the dictionary and evaluates both downstream models
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Run dictionary retrieval, ridge and LSTM using SBERT throughout.')
    parser.add_argument('--recurrent', choices = ('gru', 'lstm'), default = RECURRENT)
    for name, value in [('corpus', CORPUS), ('submissions', SUBMISSIONS), ('cache_root', CACHE_ROOT), ('results_root', RESULTS_ROOT)]:
        parser.add_argument('--' + name.replace('_', '-'), type = Path, default = Path(value))
    for name, value in [('model_id', MODEL_ID), ('model_revision', MODEL_REVISION), ('max_length', MAX_LENGTH),
                         ('device', DEVICE), ('batch_size', BATCH_SIZE), ('top_k', TOP_K), ('date_policy', DATE_POLICY),
                         ('chunk_size', CHUNK_SIZE), ('folds', FOLDS), ('repeats', REPEATS), ('seed', SEED),
                         ('components', COMPONENTS), ('ridge_alpha', RIDGE_ALPHA), ('hidden', HIDDEN), ('dropout', DROPOUT),
                         ('epochs', EPOCHS), ('learning_rate', LEARNING_RATE), ('weight_decay', WEIGHT_DECAY)]:
        parser.add_argument('--' + name.replace('_', '-'), type = type(value), default = value)
    run(parser.parse_args())

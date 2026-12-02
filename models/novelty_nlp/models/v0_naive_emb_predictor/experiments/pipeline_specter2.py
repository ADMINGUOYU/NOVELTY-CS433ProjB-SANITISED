# file: pipeline_specter2.py
# Build a SPECTER2-base dictionary, retrieve context and evaluate ridge and LSTM
# run with `python -m models.novelty_nlp.models.v0_naive_emb_predictor.experiments.pipeline_specter2`

from __future__ import annotations

# [SETUP] ====================================
# Source datasets, weight cache and output locations
SUBMISSIONS = './data/novelty_nlp/peerread/submissions.csv'
CORPUS = './data/novelty_nlp/openalex_dataset/works.csv'
CACHE_ROOT = './data/novelty_nlp/cache'
RESULTS_ROOT = './results'

# SPECTER2-base only: no task adapter; preserves the installed Transformers 5.1.0
MODEL_ID = 'allenai/specter2_base'
MODEL_REVISION = 'main'
MAX_LENGTH = 512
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
from pathlib import Path
import numpy as np
from utility.logging import log


# [Class] Frozen encoder shared by dictionary papers and submissions
class SpecterEncoder:
    """
    Encode title and abstract using SPECTER2-base CLS vectors, without a task adapter.
    """

    def __init__(self, model, tokenizer, device: str, max_length: int) -> None:
        self.model = model.to(device).eval().requires_grad_(False)
        self.tokenizer = tokenizer
        self.device = device
        self.max_length = max_length
        self.dimension = model.config.hidden_size

    def encode(self, records: list[dict]) -> np.ndarray:
        import torch
        if not records:
            return np.empty((0, self.dimension), dtype = np.float32)
        # Use the same recipe for corpus and query; missing corpus abstracts remain empty.
        texts = [row['title'] + self.tokenizer.sep_token + row['abstract'] for row in records]
        inputs = self.tokenizer(texts, padding = True, truncation = True, max_length = self.max_length,
                                return_tensors = 'pt', return_token_type_ids = False)
        with torch.inference_mode():
            vectors = self.model(**{name: value.to(self.device) for name, value in inputs.items()}).last_hidden_state[:, 0, :].cpu().numpy()
        if not np.isfinite(vectors).all():
            raise ValueError('The encoder produced non-finite embeddings.')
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
    import transformers
    import huggingface_hub
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoTokenizer, AutoModel
    from models.novelty_nlp.models.v0_naive_emb_predictor.pipeline import run as run_pipeline

    # Pin the resolved weights and record the exact encoding recipe with the dictionary.
    model_sha = HfApi().model_info(args.model_id, revision = args.model_revision).sha
    model_path = snapshot_download(args.model_id, revision = model_sha, cache_dir = str(locations['HF_HUB_CACHE']),
                                   allow_patterns = ['*.json', '*.txt', '*.safetensors', '*.bin', '*.model', 'README.md', 'LICENSE*'])
    encoder = SpecterEncoder(AutoModel.from_pretrained(model_path, local_files_only = True),
                             AutoTokenizer.from_pretrained(model_path, local_files_only = True), args.device, args.max_length)
    provenance = {'encoder_variant': 'SPECTER2-base without task adapter', 'model_id': args.model_id,
                  'model_commit': model_sha, 'dimension': encoder.dimension, 'max_length': args.max_length,
                  'pooling': 'CLS', 'text_recipe': 'title + SEP + abstract',
                  'transformers_version': transformers.__version__, 'huggingface_hub_version': huggingface_hub.__version__}
    log(f'Building the dictionary and encoding submissions with SPECTER2-base; then evaluating ridge and {args.recurrent.upper()}.')
    return run_pipeline(args, encoder = encoder, encoder_provenance = provenance, experiment = 'specter2', recurrent = args.recurrent)


# [Main] One launch builds the dictionary and evaluates both downstream models
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Run dictionary retrieval, ridge and LSTM using SPECTER2-base throughout.')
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

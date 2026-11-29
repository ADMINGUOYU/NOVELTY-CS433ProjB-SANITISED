# file: model.py
# loads a trusted upstream TensorFlow SavedModel
# [WARNING] requires TensorFlow library

# import for type hinting
from __future__ import annotations

# import libraries
from pathlib import Path


# [Override] Function (load_original)
def load_original(path: str | Path):
    """
    Load a trusted upstream TensorFlow SavedModel
    """
    import tensorflow as tf
    return tf.saved_model.load(str(path))

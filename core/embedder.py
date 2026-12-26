"""CLIP embeddings for images and text.

An "embedding" is a list of 512 numbers that describes what a picture (or a
sentence) is about. CLIP makes them so that similar things get similar
numbers, whether they are photos or text. So a photo of a found item can be
compared with another photo AND with a written description like "black
umbrella". The model is loaded once and reused.

``sentence-transformers`` (and PyTorch) are imported lazily so that modules
which only need ``cosine`` - and the unit tests - do not pay the import cost.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

import config
from core import load_once


@load_once
def get_model():
    """Load the CLIP model once (downloads ~600 MB on first use)."""
    from sentence_transformers import SentenceTransformer

    try:  # already downloaded: skip the slow online check for updates
        return SentenceTransformer(config.CLIP_MODEL_NAME, local_files_only=True)
    except Exception:  # first run: download it
        return SentenceTransformer(config.CLIP_MODEL_NAME)


def embed_image(pil_image: Image.Image) -> np.ndarray:
    """Return the L2-normalised CLIP embedding of an image."""
    vector = get_model().encode(pil_image.convert("RGB"), normalize_embeddings=True,
                                convert_to_numpy=True, show_progress_bar=False)
    return np.asarray(vector, dtype=np.float32)


def embed_text(text: str | list[str]) -> np.ndarray:
    """Return the L2-normalised CLIP embedding of a text (one row each for a list)."""
    vector = get_model().encode(text, normalize_embeddings=True,
                                convert_to_numpy=True, show_progress_bar=False)
    return np.asarray(vector, dtype=np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """How alike two embeddings are: 1 = same direction, 0 = unrelated (0.0 if either is all zeros)."""
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / norm) if norm else 0.0

"""Embedding wrapper around sentence-transformers all-MiniLM-L6-v2."""

from __future__ import annotations

from .config import EMBEDDING_MODEL

_model = None


def get_model():
    """Load the model once, lazily (keeps Gradio startup fast)."""
    global _model
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise RuntimeError(
                "sentence-transformers is required. Install it with `pip install -r requirements.txt`."
            ) from exc
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Return L2-normalised vectors (cosine similarity = 1 - Chroma distance)."""
    if not texts:
        return []
    vectors = get_model().encode(
        texts,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return [[float(value) for value in vector] for vector in vectors]

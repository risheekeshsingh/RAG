import logging
import os
import threading
import time
from typing import Any

import numpy as np

from app.core.config import settings

logger = logging.getLogger(__name__)

# Prevent HuggingFace tokenizers fork warnings on multi-threaded servers.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Recommended query instruction prefix for BAAI/bge-small-en-v1.5 retrieval.
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_model_lock = threading.Lock()
_model: Any | None = None
_model_name_loaded: str | None = None
_last_model_load_seconds: float = 0.0


def get_embedding_model() -> Any:
    """Lazily load and cache the local sentence-transformers embedding model."""
    global _model, _model_name_loaded, _last_model_load_seconds
    target_name = settings.embedding_model_name

    if _model is not None and _model_name_loaded == target_name:
        return _model

    with _model_lock:
        if _model is not None and _model_name_loaded == target_name:
            return _model

        from sentence_transformers import SentenceTransformer

        started = time.perf_counter()
        try:
            # Prefer cached local snapshot so startup/uploads never stall on Hub HTTP checks.
            _model = SentenceTransformer(target_name, local_files_only=True)
        except Exception:
            _model = SentenceTransformer(target_name)
        _model_name_loaded = target_name
        _last_model_load_seconds = time.perf_counter() - started
        logger.info("Loaded embedding model in %.3fs", _last_model_load_seconds)
        return _model


def is_embedding_model_loaded() -> bool:
    """Return True when the configured embedding model is already cached in RAM."""
    return _model is not None and _model_name_loaded == settings.embedding_model_name


def get_last_model_load_seconds() -> float:
    """Return duration of the most recent cold embedding model load."""
    return _last_model_load_seconds


def warmup_embedding_model() -> None:
    """Load the embedding model and warm CPU inference kernels cleanly in RAM."""
    model = get_embedding_model()
    model.encode(
        ["warmup"],
        batch_size=1,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )


def get_tokenizer() -> Any:
    """Return the exact tokenizer used by the configured embedding model."""
    return get_embedding_model().tokenizer


def embed_texts(texts: list[str], *, batch_size: int | None = None) -> np.ndarray:
    """Generate L2-normalized float32 embeddings in batches strictly in RAM."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    active_batch_size = settings.embedding_batch_size if batch_size is None else batch_size
    model = get_embedding_model()
    vectors = model.encode(
        texts,
        batch_size=active_batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.ascontiguousarray(vectors, dtype=np.float32)


def embed_query(query: str) -> np.ndarray:
    """Generate a normalized float32 embedding for a search query."""
    model_name = settings.embedding_model_name.lower()
    prepared_query = (
        f"{_BGE_QUERY_PREFIX}{query.strip()}"
        if "bge-" in model_name
        else query.strip()
    )
    vectors = embed_texts([prepared_query], batch_size=1)
    return np.ascontiguousarray(vectors, dtype=np.float32)

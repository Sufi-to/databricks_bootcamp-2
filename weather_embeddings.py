"""
Shared embedding utilities for both Part 2 ingestion and Part 3 retrieval.

The model is cached once per Python process. It is not reconstructed for each
HTTP request.
"""

from __future__ import annotations

import hashlib
import os
import threading
from typing import Iterable

import numpy as np
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL_NAME = os.environ.get(
    "WEATHER_EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)
EMBEDDING_DIM = 384
CHUNK_SIZE = int(os.environ.get("WEATHER_CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.environ.get("WEATHER_CHUNK_OVERLAP", "100"))
MODEL_CACHE = os.environ.get("HF_HOME", "/tmp/huggingface")

_model: SentenceTransformer | None = None
_model_lock = threading.Lock()


def get_embedding_model() -> SentenceTransformer:
    """Return one application-scoped SentenceTransformer instance."""
    global _model

    if _model is None:
        with _model_lock:
            if _model is None:
                local_path = os.environ.get("WEATHER_EMBEDDING_MODEL_PATH")
                model_ref = local_path or EMBEDDING_MODEL_NAME

                _model = SentenceTransformer(
                    model_ref,
                    device="cpu",
                    cache_folder=MODEL_CACHE,
                )

                actual_dim = _model.get_sentence_embedding_dimension()
                if actual_dim != EMBEDDING_DIM:
                    raise RuntimeError(
                        f"{model_ref!r} emits {actual_dim} dimensions; "
                        f"weather_embeddings requires {EMBEDDING_DIM}."
                    )

    return _model


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """
    Sliding character window matching the homework convention:
    CHUNK_SIZE=800, CHUNK_OVERLAP=100.
    """
    if not isinstance(text, str):
        return []

    text = " ".join(text.split())
    if not text:
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    if len(text) <= chunk_size:
        return [text]

    step = chunk_size - overlap
    chunks: list[str] = []

    for start in range(0, len(text), step):
        chunk = text[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(text):
            break

    return chunks


def embed_texts(texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Embed texts as normalized 384-dimensional float vectors."""
    if not texts:
        return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

    model = get_embedding_model()
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return np.asarray(vectors, dtype=np.float32)


def embed_query(query: str) -> list[float]:
    vectors = embed_texts([query], batch_size=1)
    return vectors[0].tolist()


def vector_literal(vector: Iterable[float]) -> str:
    """
    pgvector text input format, passed to psycopg2 as %s::vector.
    Example: [0.12,-0.04,...]
    """
    return "[" + ",".join(f"{float(value):.9g}" for value in vector) + "]"


def embedding_row_id(document_id: str, chunk_index: int) -> str:
    stable = f"{document_id}|{chunk_index}|{EMBEDDING_MODEL_NAME}"
    return "weather-emb:" + hashlib.sha256(stable.encode("utf-8")).hexdigest()

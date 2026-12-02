"""Sentence-Transformers embeddings (local, CPU).

One model instance is loaded once and shared: documentation retrieval now,
semantic duplicate-question detection in Phase 5.

BAAI/bge-small-en-v1.5: 384-dimensional, small enough for CPU, strong on
retrieval benchmarks. BGE models expect a short instruction in front of search
QUERIES (not documents); embed_query adds it.
"""

import logging
import time
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from backend.config import get_settings

logger = logging.getLogger("embeddings")

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


@lru_cache
def get_embedding_model() -> SentenceTransformer:
    started = time.perf_counter()
    model = SentenceTransformer(get_settings().embedding_model, device="cpu")
    logger.info("embedding_model_loaded name=%s duration_ms=%d", get_settings().embedding_model,
                (time.perf_counter() - started) * 1000)
    return model


def embed_documents(texts: list[str]) -> list[list[float]]:
    vectors = get_embedding_model().encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    prefix = BGE_QUERY_INSTRUCTION if "bge" in get_settings().embedding_model.lower() else ""
    return get_embedding_model().encode(prefix + text, normalize_embeddings=True).tolist()

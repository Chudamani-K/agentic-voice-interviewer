"""Semantic search over the documentation in ChromaDB.

Basic vector retrieval with an optional topic filter. Hybrid search and
reranking are NOT added: the retrieval evaluation did not show a need for them
(see evaluation results).
"""

import logging
import time
from functools import lru_cache

from backend.config import get_settings
from backend.knowledge_base.embeddings import embed_query
from backend.knowledge_base.ingestion import collection_name, get_chroma_client
from backend.services import metrics

logger = logging.getLogger("retriever")


@lru_cache
def _get_collection(name: str):
    return get_chroma_client().get_collection(name)


def search(query: str, topic: str | None = None, k: int | None = None, collection: str | None = None) -> list[dict]:
    """Return the k most similar chunks: [{"text", "score", "topic", "concept", "source_url", "section_title", ...}].

    score is cosine similarity (1.0 = identical direction).
    """
    settings = get_settings()
    k = k or settings.retrieval_top_k
    name = collection or collection_name(settings.chunk_size, settings.chunk_overlap)

    started = time.perf_counter()
    result = _get_collection(name).query(
        query_embeddings=[embed_query(query)],
        n_results=k,
        where={"topic": topic} if topic else None,
    )
    chunks = [
        {"text": text, "score": round(1 - distance, 4), **metadata}
        for text, distance, metadata in zip(result["documents"][0], result["distances"][0], result["metadatas"][0])
    ]
    duration_ms = (time.perf_counter() - started) * 1000
    metrics.record("retrieval", "search", duration_ms)
    logger.info("retrieval topic=%s k=%d duration_ms=%d", topic, k, duration_ms)
    return chunks

"""Knowledge tools used by the agents (plain Python functions, not LLM tools).

- search_documentation: semantic search with topic filter (never crashes the interview)
- get_topic_concepts:   concept names from the YAML catalogue
- format_documentation_context: retrieved chunks -> compact, numbered prompt context
- source_references:    unique source links to store with a question
"""

import logging

from backend.knowledge_base import retriever
from backend.knowledge_base.loaders import load_concept_catalogue

logger = logging.getLogger("knowledge_tools")

MAX_CONTEXT_CHARS_PER_CHUNK = 900  # keeps prompts small for free-tier token limits


def search_documentation(query: str, topic: str | None = None, k: int | None = None) -> list[dict]:
    """Retrieve documentation chunks. Returns [] if the knowledge base is not built yet,
    so the interview still works (questions are then generated without grounding)."""
    try:
        return retriever.search(query, topic=topic, k=k)
    except Exception as error:  # missing collection, model download problem, ...
        logger.warning("documentation search unavailable (%s: %s); continuing without RAG",
                       type(error).__name__, str(error)[:200])
        return []


def get_topic_concepts(topic: str) -> list[str]:
    return [concept["name"] for concept in load_concept_catalogue().get(topic, [])]


def format_documentation_context(chunks: list[dict]) -> str:
    if not chunks:
        return "(no reference documentation available)"
    blocks = []
    for number, chunk in enumerate(chunks, start=1):
        text = chunk["text"]
        if len(text) > MAX_CONTEXT_CHARS_PER_CHUNK:
            text = text[:MAX_CONTEXT_CHARS_PER_CHUNK].rsplit(" ", 1)[0] + " ..."
        blocks.append(f"[{number}] {text}\n(source: {chunk['source_url']})")
    return "\n\n".join(blocks)


def source_references(chunks: list[dict]) -> list[dict]:
    seen, references = set(), []
    for chunk in chunks:
        key = (chunk["source_url"], chunk["section_title"])
        if key not in seen:
            seen.add(key)
            references.append({"url": chunk["source_url"], "section": chunk["section_title"]})
    return references

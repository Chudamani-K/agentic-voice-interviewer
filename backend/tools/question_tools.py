"""Question tools: previous questions, semantic duplicate detection, saving questions.

Duplicate detection reuses the knowledge base's embedding model (bge-small) and
stores question embeddings in PostgreSQL, so no separate vector database is needed.
A candidate has at most a few hundred past questions, so comparing in Python is fast.
"""

import logging

from backend.config import get_settings
from backend.database import repository
from backend.knowledge_base.embeddings import embed_documents

logger = logging.getLogger("question_tools")


def embed_question(text: str) -> list[float]:
    # Questions are compared with questions (symmetric), so no query instruction prefix.
    return embed_documents([text])[0]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    # embeddings are normalised, so the dot product is the cosine similarity
    return sum(x * y for x, y in zip(a, b))


def get_previous_questions(state: dict, topic: str) -> list[dict]:
    """Questions already asked in this interview plus this candidate's past questions on the topic.

    Each item: {"text", "concept", "embedding"}.
    """
    previous = [
        {"text": record["question"]["text"], "concept": record["question"]["concept"],
         "embedding": record["question"].get("embedding")}
        for record in state.get("qa_history", [])
    ]
    try:
        for row in repository.get_previous_questions(state["candidate_id"], topic, exclude_interview_id=state["thread_id"]):
            previous.append({"text": row["question_text"], "concept": row["concept"], "embedding": list(row["embedding"])})
    except Exception as error:
        logger.warning("previous questions unavailable (%s: %s)", type(error).__name__, error)
    return [item for item in previous if item["embedding"]]


def find_duplicate(embedding: list[float], concept: str, previous: list[dict]) -> dict | None:
    """Return the most similar previous question if it counts as a duplicate, else None.

    Duplicate = very similar wording (>= duplicate_threshold), or similar wording while
    testing the same concept (>= same_concept_duplicate_threshold). Related questions on
    different concepts are allowed.
    """
    settings = get_settings()
    best, best_score = None, -1.0
    for item in previous:
        score = cosine_similarity(embedding, item["embedding"])
        same_concept = item["concept"].strip().lower() == concept.strip().lower()
        if score >= settings.duplicate_threshold or (same_concept and score >= settings.same_concept_duplicate_threshold):
            if score > best_score:
                best, best_score = item, score
    return {**best, "similarity": round(best_score, 3)} if best else None


def save_question(state: dict, question: dict) -> None:
    try:
        repository.save_question(state["thread_id"], state["candidate_id"], question, question["embedding"])
    except Exception as error:
        logger.error("could not save question (%s: %s)", type(error).__name__, error)

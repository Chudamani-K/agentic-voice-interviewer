"""Memory tools: long-term candidate memory for the agents (plain Python functions).

- retrieve_candidate_history: what we know about the candidate before a new interview
- compare_with_previous:      topic score changes vs the previous interview (deterministic)
- update_candidate_performance: store the finished interview's report and topic scores

Memory never blocks an interview: if the database is unavailable, an empty history
is returned and saving failures are logged.
"""

import logging

from backend.config import get_settings
from backend.database import repository

logger = logging.getLogger("memory_tools")

MAX_WEAK_CONCEPTS_PER_TOPIC = 3


def empty_history() -> dict:
    return {"previous_interviews": 0, "last_overall_score": None, "topic_scores": {},
            "weak_concepts": {}, "strong_concepts": {}, "summaries": []}


def retrieve_candidate_history(candidate_id: str, topics: list[str], current_interview_id: str | None = None) -> dict:
    """Summarise the candidate's past interviews for the selected topics."""
    try:
        interviews = repository.get_completed_interviews(candidate_id, exclude_interview_id=current_interview_id)
        if not interviews:
            return empty_history()
        topic_scores = repository.get_latest_topic_scores(candidate_id, topics, exclude_interview_id=current_interview_id)
        concept_scores = repository.get_concept_scores(candidate_id, topics, exclude_interview_id=current_interview_id)
    except Exception as error:  # database down: interview continues without personalisation
        logger.warning("candidate history unavailable (%s: %s)", type(error).__name__, error)
        return empty_history()

    threshold = get_settings().follow_up_threshold
    weak, strong = {}, {}
    for row in concept_scores:  # already sorted weakest first
        target = weak if row["average_score"] < threshold else strong if row["average_score"] >= 8 else None
        if target is not None and len(target.setdefault(row["topic"], [])) < MAX_WEAK_CONCEPTS_PER_TOPIC:
            target[row["topic"]].append(row["concept"])

    return {
        "previous_interviews": len(interviews),
        "last_overall_score": interviews[0]["overall_score"],
        "topic_scores": {topic: round(row["average_score"], 1) for topic, row in topic_scores.items()},
        "weak_concepts": weak,
        "strong_concepts": strong,
        "summaries": [interview["report"]["summary"] for interview in interviews[:2] if interview.get("report")],
    }


def compare_with_previous(current_topic_scores: list[dict], previous_topic_scores: dict[str, float]) -> list[dict]:
    """Per-topic change vs the last interview that covered the topic."""
    changes = []
    for item in current_topic_scores:
        previous = previous_topic_scores.get(item["topic"])
        if previous is not None:
            changes.append({
                "topic": item["topic"],
                "previous": previous,
                "current": item["average_score"],
                "change": round(item["average_score"] - previous, 1),
            })
    return changes


def describe_changes(changes: list[dict]) -> str | None:
    """One readable line, e.g. 'RAG 4.2 -> 6.8 (+2.6); FastAPI 7.0 -> 6.5 (-0.5)'."""
    if not changes:
        return None
    return "; ".join(f"{c['topic']} {c['previous']} -> {c['current']} ({c['change']:+.1f})" for c in changes)


def start_interview_record(state: dict) -> None:
    try:
        repository.create_interview(state["thread_id"], state["candidate_id"], state["mode"],
                                    state["selected_topics"], state["start_difficulty"], state["duration_minutes"])
    except Exception as error:
        logger.error("could not save interview start (%s: %s)", type(error).__name__, error)


def save_answer(state: dict, record: dict) -> None:
    try:
        repository.save_evaluation(state["thread_id"], state["candidate_id"], record["question"], record["answer"],
                                   record["input_type"], record["evaluation"])
    except Exception as error:
        logger.error("could not save evaluation (%s: %s)", type(error).__name__, error)


def update_candidate_performance(interview_id: str, candidate_id: str, report: dict) -> None:
    try:
        repository.complete_interview(interview_id, candidate_id, report)
    except Exception as error:
        logger.error("could not save interview report (%s: %s)", type(error).__name__, error)

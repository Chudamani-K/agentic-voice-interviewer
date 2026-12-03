"""Candidate history and progress endpoints (long-term memory)."""

from fastapi import APIRouter, HTTPException

from backend.database import repository
from backend.tools import memory_tools

router = APIRouter(prefix="/candidates", tags=["history"])


@router.get("/{candidate_id}/interviews")
def interview_history(candidate_id: str) -> list[dict]:
    """All interviews of a candidate, newest first (completed and unfinished)."""
    return repository.to_json_safe(repository.get_interview_history(candidate_id))


@router.get("/{candidate_id}/interviews/{interview_id}")
def interview_detail(candidate_id: str, interview_id: str) -> dict:
    """Report plus every question, answer, score, feedback and missed point of one interview."""
    detail = repository.get_interview_detail(candidate_id, interview_id)
    if detail is None:
        raise HTTPException(404, "Interview not found for this candidate")
    return repository.to_json_safe([detail])[0]


@router.get("/{candidate_id}/progress")
def candidate_progress(candidate_id: str) -> dict:
    """Topic score trend over time, plus the weak and strong concepts from past interviews."""
    trend = repository.to_json_safe(repository.get_topic_score_trend(candidate_id))
    topics = sorted({row["topic"] for row in trend})
    history = memory_tools.retrieve_candidate_history(candidate_id, topics)
    return {
        "topic_score_trend": trend,
        "weak_concepts": history["weak_concepts"],
        "strong_concepts": history["strong_concepts"],
        "previous_interviews": history["previous_interviews"],
    }

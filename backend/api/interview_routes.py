"""Interview endpoints.

Endpoints are plain `def` (not async): the graph and PostgresSaver are
synchronous, and FastAPI runs `def` endpoints in a thread pool.
"""

from fastapi import APIRouter, HTTPException, Request

from backend.config import AVAILABLE_TOPICS, DIFFICULTY_LEVELS
from backend.schemas import InterviewReport, InterviewStatusResponse, StartInterviewRequest, TextAnswerRequest
from backend.services import interview_service
from backend.services.interview_service import (
    AnswerConflictError,
    InterviewNotFoundError,
    InvalidInterviewRequestError,
)

router = APIRouter(prefix="/interviews", tags=["interviews"])


def _graph(request: Request):
    return request.app.state.graph


@router.get("/options")
def interview_options() -> dict:
    """Topics, difficulties and durations the frontend can offer."""
    return {"topics": AVAILABLE_TOPICS, "difficulties": DIFFICULTY_LEVELS, "durations": [15, 30]}


@router.post("", response_model=InterviewStatusResponse)
def create_and_start_interview(body: StartInterviewRequest, request: Request):
    """Create an interview, plan it and return the first question (graph pauses at interrupt).

    Topic mode: send `topics`. Resume mode: send `resume_id` from POST /resumes (no topics:
    a combined resume + manual topics mode is intentionally not supported).
    """
    if body.mode == "topic":
        unknown = [topic for topic in body.topics if topic not in AVAILABLE_TOPICS]
        if not body.topics or unknown:
            raise HTTPException(422, f"Choose topics from {AVAILABLE_TOPICS}. Unknown: {unknown}")
    elif body.topics:
        raise HTTPException(422, "Resume mode chooses topics from the resume; do not send topics.")
    try:
        return interview_service.start_interview(_graph(request), body)
    except InvalidInterviewRequestError as error:
        raise HTTPException(400, str(error)) from error


@router.get("/{thread_id}", response_model=InterviewStatusResponse)
def get_interview(thread_id: str, request: Request):
    """Current status: the pending question, progress, or the final report."""
    try:
        return interview_service.get_status(_graph(request), thread_id)
    except InterviewNotFoundError as error:
        raise HTTPException(404, "Interview not found") from error


@router.post("/{thread_id}/answers/text", response_model=InterviewStatusResponse)
def submit_text_answer(thread_id: str, body: TextAnswerRequest, request: Request):
    """Submit a typed answer; resumes the graph and returns the next question or report."""
    try:
        return interview_service.submit_answer(_graph(request), thread_id, body.question_id, body.answer, "text")
    except InterviewNotFoundError as error:
        raise HTTPException(404, "Interview not found") from error
    except AnswerConflictError as error:
        raise HTTPException(409, str(error)) from error


@router.post("/{thread_id}/retry", response_model=InterviewStatusResponse)
def retry_interview(thread_id: str, request: Request):
    """Re-run a step that failed because no LLM provider was available."""
    try:
        return interview_service.retry_interview(_graph(request), thread_id)
    except InterviewNotFoundError as error:
        raise HTTPException(404, "Interview not found") from error


@router.get("/{thread_id}/report", response_model=InterviewReport)
def get_report(thread_id: str, request: Request):
    try:
        status = interview_service.get_status(_graph(request), thread_id)
    except InterviewNotFoundError as error:
        raise HTTPException(404, "Interview not found") from error
    if status.report is None:
        raise HTTPException(409, "The interview is not finished yet")
    return status.report

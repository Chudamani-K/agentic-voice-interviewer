"""Coordinates the interview graph for the API.

The API layer calls these functions; they start the graph, resume it with an
answer, and turn the checkpointed graph state into API responses.
In Phase 7 this is also where audio is transcribed before resuming the graph.
"""

import logging
import threading
import time
import uuid
from collections import defaultdict

from langgraph.types import Command

from backend.schemas import InterviewStatusResponse, StartInterviewRequest
from backend.services.llm_service import AllProvidersFailedError

logger = logging.getLogger("interview_service")


class InterviewNotFoundError(Exception):
    pass


class AnswerConflictError(Exception):
    """The answer does not belong to the question that is currently pending."""


class ModeNotAvailableError(Exception):
    pass


# One lock per interview, so two quick submissions (double click, Streamlit rerun)
# cannot both resume the same paused question.
_thread_locks: defaultdict[str, threading.Lock] = defaultdict(threading.Lock)


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def start_interview(graph, request: StartInterviewRequest) -> InterviewStatusResponse:
    if request.mode != "topic":
        raise ModeNotAvailableError("Resume-based interviews are added in Phase 6.")

    thread_id = str(uuid.uuid4())
    initial_state = {
        "thread_id": thread_id,
        "candidate_id": request.candidate_id,
        "mode": request.mode,
        "selected_topics": request.topics,
        "start_difficulty": request.difficulty,
        "duration_minutes": request.duration_minutes,
        "qa_history": [],
    }
    started = time.perf_counter()
    # Runs planner + first question, then stops at interrupt() in await_answer.
    error = _run_graph(graph, initial_state, thread_id)
    logger.info("interview_started thread_id=%s duration_ms=%d", thread_id, (time.perf_counter() - started) * 1000)
    return get_status(graph, thread_id, error)


def submit_answer(graph, thread_id: str, question_id: str, answer: str, input_type: str = "text") -> InterviewStatusResponse:
    with _thread_locks[thread_id]:
        snapshot = graph.get_state(_config(thread_id))
        if not snapshot.values:
            raise InterviewNotFoundError(thread_id)
        pending = _pending_question(snapshot)
        if pending is None:
            raise AnswerConflictError("No question is waiting for an answer in this interview.")
        if pending["question_id"] != question_id:
            raise AnswerConflictError("This answer is for a question that is no longer pending.")

        started = time.perf_counter()
        # Resume the paused graph: interrupt() in await_answer returns this value.
        error = _run_graph(
            graph,
            Command(resume={"question_id": question_id, "answer": answer, "input_type": input_type}),
            thread_id,
        )
        logger.info("turn_completed thread_id=%s turn_latency_ms=%d", thread_id, (time.perf_counter() - started) * 1000)
    return get_status(graph, thread_id, error)


def retry_interview(graph, thread_id: str) -> InterviewStatusResponse:
    """Continue an interview whose last step failed (e.g. all LLM providers were down).

    The checkpointer kept every completed step, so invoking with None simply
    re-runs the step that failed.
    """
    with _thread_locks[thread_id]:
        snapshot = graph.get_state(_config(thread_id))
        if not snapshot.values:
            raise InterviewNotFoundError(thread_id)
        error = None
        if snapshot.next and _pending_question(snapshot) is None:
            error = _run_graph(graph, None, thread_id)
    return get_status(graph, thread_id, error)


def _run_graph(graph, graph_input, thread_id: str) -> str | None:
    """Run the graph until it pauses or ends. Returns an error message if the LLMs failed.

    When every provider fails, the steps completed so far are already checkpointed,
    so the interview is not lost: the status becomes "needs_retry".
    """
    try:
        graph.invoke(graph_input, _config(thread_id))
        return None
    except AllProvidersFailedError as error:
        logger.error("graph_step_failed thread_id=%s error=%s", thread_id, error)
        return "All AI providers are currently unavailable (rate limit or outage). Please retry in a minute."


def get_status(graph, thread_id: str, error: str | None = None) -> InterviewStatusResponse:
    snapshot = graph.get_state(_config(thread_id))
    state = snapshot.values
    if not state:
        raise InterviewNotFoundError(thread_id)

    history = state.get("qa_history", [])
    plan = state.get("plan") or {}
    started_at = state.get("started_at")
    pending = _pending_question(snapshot)

    if state.get("report") and not snapshot.next:
        status = "completed"
    elif pending is not None:
        status = "waiting_for_answer"
    else:
        status = "needs_retry"

    question = None
    if pending is not None and state.get("current_question"):
        current = state["current_question"]
        question = {
            "question_id": current["question_id"],
            "text": current["text"],
            "topic": current["topic"],
            "concept": current["concept"],
            "question_type": current["question_type"],
            "difficulty": current["difficulty"],
            "is_follow_up": current["is_follow_up"],
            "sources": current.get("sources", []),
        }

    last_evaluation = None
    if history:
        evaluation = history[-1]["evaluation"]
        last_evaluation = {
            "overall_score": evaluation["overall_score"],
            "feedback": evaluation["feedback"],
            "missing_concepts": evaluation["missing_concepts"],
        }

    return InterviewStatusResponse(
        thread_id=thread_id,
        status=status,
        question=question,
        questions_answered=len(history),
        planned_questions=plan.get("total_questions", 0),
        elapsed_minutes=round((time.time() - started_at) / 60, 1) if started_at else 0.0,
        duration_minutes=state["duration_minutes"],
        last_evaluation=last_evaluation,
        last_decision=state.get("last_decision"),
        report=state.get("report"),
        error=error if status == "needs_retry" else None,
    )


def _pending_question(snapshot) -> dict | None:
    """Return the interrupt payload if the graph is paused waiting for an answer."""
    for item in snapshot.interrupts or ():
        if isinstance(item.value, dict) and "question_id" in item.value:
            return item.value
    return None

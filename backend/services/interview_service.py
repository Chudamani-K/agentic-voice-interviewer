"""Coordinates the interview graph for the API.

The API layer calls these functions; they start the graph, resume it with an
answer, and turn the checkpointed graph state into API responses.

Voice lives here, OUTSIDE the graph: questions are turned into speech on request,
and recorded answers are transcribed before the graph is resumed with plain text.
The graph only ever sees text, so voice and typed answers follow the same workflow.
"""

import logging
import threading
import time
import uuid
from collections import OrderedDict, defaultdict

from langgraph.types import Command

from backend.config import get_settings
from backend.database import repository
from backend.schemas import InterviewStatusResponse, StartInterviewRequest, TranscriptionResult
from backend.services import metrics, speech_to_text, text_to_speech
from backend.services.llm_service import AllProvidersFailedError
from backend.tools import resume_tools

logger = logging.getLogger("interview_service")


class InterviewNotFoundError(Exception):
    pass


class AnswerConflictError(Exception):
    """The answer does not belong to the question that is currently pending."""


class InvalidInterviewRequestError(Exception):
    """The request cannot start an interview (unknown resume, no supported topics, ...)."""


# One lock per interview, so two quick submissions (double click, Streamlit rerun)
# cannot both resume the same paused question.
_thread_locks: defaultdict[str, threading.Lock] = defaultdict(threading.Lock)


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def start_interview(graph, request: StartInterviewRequest) -> InterviewStatusResponse:
    thread_id = str(uuid.uuid4())
    initial_state = {
        "thread_id": thread_id,
        "candidate_id": request.candidate_id,
        "mode": request.mode,
        "duration_minutes": request.duration_minutes,
        "qa_history": [],
    }
    if request.mode == "topic":
        if not request.topics:
            raise InvalidInterviewRequestError("Select at least one topic.")
        initial_state.update(selected_topics=request.topics, start_difficulty=request.difficulty or "medium",
                             resume_id=None, resume=None)
    else:
        initial_state.update(_resume_mode_state(request))

    started = time.perf_counter()
    # Runs planner + first question, then stops at interrupt() in await_answer.
    error = _run_graph(graph, initial_state, thread_id)
    metrics.record("turn", "start_interview", (time.perf_counter() - started) * 1000)
    logger.info("interview_started thread_id=%s duration_ms=%d", thread_id, (time.perf_counter() - started) * 1000)
    return _status_with_audio_prefetch(graph, thread_id, error)


def _resume_mode_state(request: StartInterviewRequest) -> dict:
    """Topics and difficulty for a resume interview come from the parsed resume (POST /resumes)."""
    if not request.resume_id:
        raise InvalidInterviewRequestError("Resume mode needs a resume_id from POST /resumes.")
    resume = repository.get_resume(request.resume_id)
    if resume is None:
        raise InvalidInterviewRequestError("Resume not found. Upload it again.")
    if resume["candidate_id"] != request.candidate_id:
        raise InvalidInterviewRequestError("This resume belongs to a different candidate ID.")
    topics = resume_tools.select_topics(resume["topic_evidence"], request.duration_minutes)
    if not topics:
        raise InvalidInterviewRequestError(
            "No supported topics (Python, Machine Learning, RAG, LangChain and LangGraph, FastAPI) "
            "were found in this resume or job description.")
    evidence = [item for item in resume["topic_evidence"] if item["topic"] in topics]
    return {
        "selected_topics": topics,
        "start_difficulty": request.difficulty or resume_tools.suggest_difficulty(resume["profile"]["years_of_experience"]),
        "resume_id": request.resume_id,
        "resume": {"profile": resume["profile"], "topic_evidence": evidence,
                   "job_description": resume["job_description"]},
    }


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
        metrics.record("turn", f"answer_{input_type}", (time.perf_counter() - started) * 1000)
        logger.info("turn_completed thread_id=%s turn_latency_ms=%d", thread_id, (time.perf_counter() - started) * 1000)
    return _status_with_audio_prefetch(graph, thread_id, error)


# ---------------------------------------------------------------------------
# Voice
# ---------------------------------------------------------------------------
_audio_cache: OrderedDict[str, bytes] = OrderedDict()  # question_id -> MP3 (small LRU)
AUDIO_CACHE_SIZE = 64


_audio_in_progress: dict[str, threading.Event] = {}  # question_id -> set when synthesis finished
_audio_lock = threading.Lock()


def question_audio(graph, thread_id: str, question_id: str) -> bytes | None:
    """Spoken version of a question (Edge TTS). None if TTS is unavailable.

    Usually already prepared in the background (prefetch_question_audio) while the
    frontend was rendering the question, so this returns immediately.
    """
    question = _find_question(graph, thread_id, question_id)
    return _synthesize_once(question_id, question["text"])


def prefetch_question_audio(status: InterviewStatusResponse) -> None:
    """Start generating the pending question's audio in a background thread."""
    if status.question is not None:
        threading.Thread(target=_synthesize_once, args=(status.question.question_id, status.question.text),
                         daemon=True).start()


def _synthesize_once(question_id: str, text: str) -> bytes | None:
    """Synthesize each question at most once, even if requested twice at the same time."""
    with _audio_lock:
        if question_id in _audio_cache:
            _audio_cache.move_to_end(question_id)
            return _audio_cache[question_id]
        event = _audio_in_progress.get(question_id)
        owner = event is None
        if owner:
            event = _audio_in_progress[question_id] = threading.Event()
    if not owner:  # another thread is already synthesizing this question
        event.wait(timeout=30)
        return _audio_cache.get(question_id)

    audio = text_to_speech.synthesize_speech(text)
    with _audio_lock:
        if audio:
            _audio_cache[question_id] = audio
            if len(_audio_cache) > AUDIO_CACHE_SIZE:
                _audio_cache.popitem(last=False)
        _audio_in_progress.pop(question_id, None)
    event.set()
    return audio


def transcribe_answer(graph, thread_id: str, audio: bytes, model_size: str | None = None) -> TranscriptionResult:
    """Transcribe a recorded answer for the interview's current question (does not submit it)."""
    snapshot = graph.get_state(_config(thread_id))
    if not snapshot.values:
        raise InterviewNotFoundError(thread_id)
    question = snapshot.values.get("current_question") or {}
    context = f"Topic: {question.get('topic', '')}. Concept: {question.get('concept', '')}."
    return speech_to_text.transcribe(audio, model_size, context=context)


def submit_audio_answer(graph, thread_id: str, question_id: str, audio: bytes,
                        model_size: str | None = None) -> tuple[TranscriptionResult, InterviewStatusResponse]:
    """Transcribe the recording, then resume the graph with the transcript (input_type="audio")."""
    _check_pending(graph, thread_id, question_id)  # fail fast before spending time on transcription
    transcription = transcribe_answer(graph, thread_id, audio, model_size)
    return transcription, submit_answer(graph, thread_id, question_id, transcription.text, "audio")


def _check_pending(graph, thread_id: str, question_id: str) -> None:
    snapshot = graph.get_state(_config(thread_id))
    if not snapshot.values:
        raise InterviewNotFoundError(thread_id)
    pending = _pending_question(snapshot)
    if pending is None or pending["question_id"] != question_id:
        raise AnswerConflictError("This question is not waiting for an answer.")


def _find_question(graph, thread_id: str, question_id: str) -> dict:
    """The pending question or an already answered one of this interview."""
    state = graph.get_state(_config(thread_id)).values
    if not state:
        raise InterviewNotFoundError(thread_id)
    candidates = [state.get("current_question") or {}] + [record["question"] for record in state.get("qa_history", [])]
    for question in candidates:
        if question.get("question_id") == question_id:
            return question
    raise InterviewNotFoundError(f"question {question_id}")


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
    return _status_with_audio_prefetch(graph, thread_id, error)


def _status_with_audio_prefetch(graph, thread_id: str, error: str | None) -> InterviewStatusResponse:
    status = get_status(graph, thread_id, error)
    if get_settings().prefetch_question_audio:
        prefetch_question_audio(status)
    return status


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
            "project": current.get("project"),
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
        candidate_id=state.get("candidate_id", ""),
        mode=state.get("mode", "topic"),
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

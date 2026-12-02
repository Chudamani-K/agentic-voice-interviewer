"""Shared LangGraph state (short-term memory of one interview).

Values are stored as plain dicts/lists (Pydantic models are converted with
model_dump()). Plain JSON-like data is easy to checkpoint, inspect and debug.
"""

import operator
from typing import Annotated, Any, TypedDict


class InterviewState(TypedDict, total=False):
    # --- set when the interview starts ---
    thread_id: str
    candidate_id: str
    mode: str  # "topic" (Phase 1) or "resume" (Phase 6)
    selected_topics: list[str]
    start_difficulty: str
    duration_minutes: int
    started_at: float  # unix time; used by the Manager for the time budget
    resume_id: str | None  # resume mode only
    resume: dict[str, Any] | None  # resume mode: {"profile", "topic_evidence", "job_description"}

    # --- long-term memory loaded before planning (memory_tools.retrieve_candidate_history) ---
    candidate_history: dict[str, Any]

    # --- Planner ---
    plan: dict[str, Any]  # {"topics": [...with question_quota...], "strategy": ..., "total_questions": n}

    # --- progress, updated by Question Generator / Manager ---
    current_topic_index: int
    current_difficulty: str
    current_question: dict[str, Any] | None  # question waiting for an answer
    last_decision: dict[str, Any] | None  # latest ManagerDecision
    completed_topics: list[str]  # topics the Manager has moved away from
    llm_manager_calls: int  # how many times the Manager used the LLM (capped)
    manager_log: Annotated[list[dict[str, Any]], operator.add]  # every decision: action, decided_by, reason

    # --- answer received through interrupt/resume ---
    last_answer: dict[str, Any] | None  # {"question_id", "answer", "input_type"}

    # One record per answered question: question + answer + evaluation.
    # `operator.add` tells LangGraph to APPEND what a node returns instead of replacing it.
    qa_history: Annotated[list[dict[str, Any]], operator.add]

    # --- Report ---
    report: dict[str, Any] | None

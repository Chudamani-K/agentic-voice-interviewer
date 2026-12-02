"""LangGraph interrupt/resume tests with the real PostgreSQL checkpointer."""

import pytest

from backend.database.connection import create_pool
from backend.config import get_settings
from backend.graph.checkpointer import create_checkpointer
from backend.graph.workflow import build_graph
from backend.schemas import StartInterviewRequest
from backend.services import interview_service
from backend.services.interview_service import AnswerConflictError

GOOD_ANSWER = "A decorator wraps a function to add behaviour without changing its code."


def _start(graph, topics=("Python",), duration=15):
    request = StartInterviewRequest(candidate_id="test-candidate", topics=list(topics), duration_minutes=duration)
    return interview_service.start_interview(graph, request)


def test_graph_pauses_at_interrupt_with_first_question(graph, fake_llm):
    status = _start(graph)
    assert status.status == "waiting_for_answer"
    assert status.question.text == "Test question number 1?"
    assert status.planned_questions == 7
    snapshot = graph.get_state({"configurable": {"thread_id": status.thread_id}})
    assert snapshot.next == ("await_answer",)


def test_resume_evaluates_and_asks_next_question_without_regenerating(graph, fake_llm):
    status = _start(graph)
    first_id = status.question.question_id
    assert fake_llm.calls["GeneratedQuestion"] == 1

    status = interview_service.submit_answer(graph, status.thread_id, first_id, GOOD_ANSWER)

    # Exactly one new question was generated on resume (the paused one was not regenerated).
    assert fake_llm.calls["GeneratedQuestion"] == 2
    assert fake_llm.calls["Evaluation"] == 1
    assert status.question.question_id != first_id
    assert status.question.text == "Test question number 2?"
    assert status.questions_answered == 1


def test_stale_or_repeated_answer_is_rejected(graph, fake_llm):
    status = _start(graph)
    first_id = status.question.question_id
    interview_service.submit_answer(graph, status.thread_id, first_id, GOOD_ANSWER)
    with pytest.raises(AnswerConflictError):
        interview_service.submit_answer(graph, status.thread_id, first_id, GOOD_ANSWER)


def test_interview_survives_restart(graph, fake_llm):
    """A brand-new pool + graph (as after an API restart) sees the same paused question."""
    status = _start(graph)
    new_pool = create_pool(get_settings())
    try:
        restarted_graph = build_graph(create_checkpointer(new_pool))
        restored = interview_service.get_status(restarted_graph, status.thread_id)
        assert restored.status == "waiting_for_answer"
        assert restored.question.question_id == status.question.question_id

        after = interview_service.submit_answer(restarted_graph, status.thread_id, status.question.question_id, GOOD_ANSWER)
        assert after.questions_answered == 1
    finally:
        new_pool.close()


def test_weak_answer_on_critical_topic_gets_follow_up(graph, fake_llm):
    fake_llm.score = 2
    fake_llm.missing = [1]
    status = _start(graph)
    status = interview_service.submit_answer(graph, status.thread_id, status.question.question_id, "I am not sure about it really")
    assert status.question.is_follow_up is True
    assert status.question.concept == "point one"


def test_full_interview_reaches_report(graph, fake_llm):
    fake_llm.topics = ["Python", "RAG"]
    fake_llm.score = 7
    status = _start(graph, topics=("Python", "RAG"))
    for _ in range(20):  # safety limit
        if status.status != "waiting_for_answer":
            break
        status = interview_service.submit_answer(graph, status.thread_id, status.question.question_id, GOOD_ANSWER)

    assert status.status == "completed"
    # Budget is 7 (Python 4, RAG 3), but each fake topic has only 3 target concepts.
    # Once all 3 Python concepts are answered well, the Manager moves on early: 3 + 3 = 6.
    assert status.questions_answered == 6
    decisions_reasons = status.report.topic_scores
    assert [item.questions_answered for item in decisions_reasons] == [3, 3]
    assert status.report.overall_score == 7.0
    assert {item.topic for item in status.report.topic_scores} == {"Python", "RAG"}
    assert fake_llm.calls["ReportNarrative"] == 1


def test_ambiguous_answer_routes_through_llm_manager_decision(graph, fake_llm):
    # All dimensions 7 but 1 of 3 key points missed -> overall 5.8: mid-range on a critical topic.
    fake_llm.score = 7
    fake_llm.missing = [1]
    fake_llm.manager_action = "follow_up"
    status = _start(graph)
    status = interview_service.submit_answer(graph, status.thread_id, status.question.question_id, GOOD_ANSWER)
    assert status.last_decision.decided_by == "llm"
    assert status.last_decision.action == "follow_up"
    assert status.question.is_follow_up is True
    assert fake_llm.calls["ManagerLLMDecision"] == 1


def test_every_manager_decision_is_logged(graph, fake_llm):
    fake_llm.topics = ["Python", "RAG"]
    status = _start(graph, topics=("Python", "RAG"))
    while status.status == "waiting_for_answer":
        status = interview_service.submit_answer(graph, status.thread_id, status.question.question_id, GOOD_ANSWER)
    state = graph.get_state({"configurable": {"thread_id": status.thread_id}}).values
    assert len(state["manager_log"]) == status.questions_answered
    assert state["manager_log"][-1]["action"] == "finish"
    assert {entry["decided_by"] for entry in state["manager_log"]} == {"rule"}  # score 6: never ambiguous
    assert state["completed_topics"] == ["Python"]


def test_llm_outage_leaves_interview_retryable(graph, fake_llm):
    status = _start(graph)
    fake_llm.fail = True
    failed = interview_service.submit_answer(graph, status.thread_id, status.question.question_id, GOOD_ANSWER)
    assert failed.status == "needs_retry"
    assert failed.error

    fake_llm.fail = False
    recovered = interview_service.retry_interview(graph, status.thread_id)
    assert recovered.status == "waiting_for_answer"
    assert recovered.questions_answered == 1  # the answer was not lost

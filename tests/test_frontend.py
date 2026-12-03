"""Streamlit page tests (streamlit.testing AppTest) with the backend API mocked.

They check that every page renders without errors and shows the right content;
the visual layout of the interview stage is checked in the browser.
"""

import sys
from pathlib import Path

import pytest

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
sys.path.insert(0, str(FRONTEND))  # pages import `api_client` and `components` like Streamlit does

import api_client  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

REPORT = {
    "overall_score": 6.4,
    "topic_scores": [
        {"topic": "RAG", "importance": "critical", "average_score": 5.2, "questions_answered": 4},
        {"topic": "Python", "importance": "high", "average_score": 8.1, "questions_answered": 3},
    ],
    "strengths": ["Clear explanation of generators"],
    "weaknesses": ["Unsure about chunk overlap"],
    "missing_concepts": ["Overlap keeps boundary sentences"],
    "communication_feedback": "Well structured.",
    "recommended_learning_topics": ["Chunking strategies"],
    "summary": "Solid Python, RAG needs work.",
    "previous_comparison": "RAG 3.0 -> 5.2 (+2.2)",
    "score_changes": [{"topic": "RAG", "previous": 3.0, "current": 5.2, "change": 2.2}],
}
QUESTIONS = [
    {"topic": "RAG", "concept": "Chunking", "question_type": "conceptual", "difficulty": "medium", "is_follow_up": False,
     "question_text": "Why chunk documents?", "answer_text": "Because of context limits.", "input_type": "audio",
     "overall_score": 5.5, "missing_concepts": ["Overlap keeps boundary sentences"], "feedback": "Mention overlap."},
]
HISTORY = [
    {"interview_id": "i-2", "mode": "topic", "topics": ["RAG", "Python"], "difficulty": "medium", "duration_minutes": 15,
     "started_at": "2026-12-03T10:00:00", "completed_at": "2026-12-03T10:15:00", "overall_score": 6.4, "answers": 7},
    {"interview_id": "i-1", "mode": "resume", "topics": ["RAG"], "difficulty": "easy", "duration_minutes": 15,
     "started_at": "2026-12-02T10:00:00", "completed_at": None, "overall_score": None, "answers": 2},
]
PROGRESS = {
    "topic_score_trend": [
        {"topic": "RAG", "average_score": 3.0, "completed_at": "2026-12-01T10:15:00", "interview_id": "i-0"},
        {"topic": "RAG", "average_score": 5.2, "completed_at": "2026-12-03T10:15:00", "interview_id": "i-2"},
        {"topic": "Python", "average_score": 8.1, "completed_at": "2026-12-03T10:15:00", "interview_id": "i-2"},
    ],
    "weak_concepts": {"RAG": ["Reranking"]},
    "strong_concepts": {"Python": ["Iterators and generators"]},
    "previous_interviews": 2,
}


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.setattr(api_client, "health", lambda: True)
    monkeypatch.setattr(api_client, "get_options", lambda: {"topics": ["Python", "RAG"],
                                                            "difficulties": ["easy", "medium", "hard"],
                                                            "durations": [15, 30]})
    monkeypatch.setattr(api_client, "get_history", lambda candidate: HISTORY)
    monkeypatch.setattr(api_client, "get_progress", lambda candidate: PROGRESS)
    monkeypatch.setattr(api_client, "get_interview_detail",
                        lambda candidate, interview_id: {"interview_id": interview_id, "report": REPORT,
                                                         "questions": QUESTIONS})


def _run(page: str) -> AppTest:
    app = AppTest.from_file(str(FRONTEND / page), default_timeout=30)
    return app


def test_home_page(backend):
    app = _run("app.py").run()
    assert not app.exception
    assert app.title[0].value == "AI Voice Interviewer"
    assert not app.error  # backend reachable


def test_home_page_warns_when_backend_is_down(backend, monkeypatch):
    monkeypatch.setattr(api_client, "health", lambda: False)
    app = _run("app.py").run()
    assert "not reachable" in app.error[0].value


def test_topic_setup_page(backend):
    app = _run("pages/2_Topic_Interview.py").run()
    assert not app.exception
    assert app.multiselect[0].options == ["Python", "RAG"]
    assert any(button.label == "Start interview" for button in app.button)


def test_completed_interview_shows_full_report(backend):
    app = _run("pages/2_Topic_Interview.py")
    app.session_state["topic_interview"] = {
        "thread_id": "i-2", "candidate_id": "candidate-1", "mode": "topic", "status": "completed",
        "question": None, "questions_answered": 7, "planned_questions": 7, "elapsed_minutes": 12.0,
        "duration_minutes": 15, "last_evaluation": None, "last_decision": None, "report": REPORT, "error": None,
    }
    app.run()
    assert not app.exception
    assert app.header[0].value == "Interview report"
    assert app.metric[0].value == "6.4 / 10"
    assert "RAG 3.0 -> 5.2" in app.info[0].value
    assert any("Q1 · RAG · 5.5/10" in expander.label for expander in app.expander)


def test_history_page_lists_interviews_and_opens_a_report(backend):
    app = _run("pages/3_Interview_History.py").run()
    assert not app.exception
    assert [metric.value for metric in app.metric][:2] == ["2", "1"]
    labels = [button.label for button in app.button]
    assert "Open report" in labels and "Continue" in labels  # completed and unfinished interviews
    next(button for button in app.button if button.label == "Open report").click().run()
    assert not app.exception
    assert any(header.value == "Interview report" for header in app.header)


def test_history_page_without_interviews(backend, monkeypatch):
    monkeypatch.setattr(api_client, "get_history", lambda candidate: [])
    app = _run("pages/3_Interview_History.py").run()
    assert "No interviews yet" in app.info[0].value

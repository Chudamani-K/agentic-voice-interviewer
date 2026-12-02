"""API tests: FastAPI app with the real Postgres checkpointer and a fake LLM."""

import pytest
from fastapi.testclient import TestClient

from backend.database.connection import set_pool
from backend.main import app

ANSWER = "A decorator wraps a function to add behaviour without changing its code."


@pytest.fixture
def client(fake_llm, db_pool):
    with TestClient(app) as test_client:  # runs the startup (lifespan) code
        yield test_client
    set_pool(db_pool)  # the app closed its own pool on shutdown; restore the shared test pool


def _start(client, **overrides):
    body = {"candidate_id": "api-test", "topics": ["Python"], "difficulty": "medium", "duration_minutes": 15}
    body.update(overrides)
    return client.post("/interviews", json=body)


def test_health_and_options(client):
    assert client.get("/health").json() == {"status": "ok"}
    options = client.get("/interviews/options").json()
    assert "Python" in options["topics"] and options["durations"] == [15, 30]


def test_start_answer_and_get_status(client):
    started = _start(client).json()
    assert started["status"] == "waiting_for_answer"
    thread_id, question_id = started["thread_id"], started["question"]["question_id"]

    answered = client.post(f"/interviews/{thread_id}/answers/text", json={"question_id": question_id, "answer": ANSWER})
    assert answered.status_code == 200
    assert answered.json()["questions_answered"] == 1
    assert answered.json()["last_evaluation"]["feedback"] == "test feedback"

    current = client.get(f"/interviews/{thread_id}").json()
    assert current["question"]["question_id"] == answered.json()["question"]["question_id"]


def test_stale_answer_returns_409(client):
    started = _start(client).json()
    thread_id, question_id = started["thread_id"], started["question"]["question_id"]
    client.post(f"/interviews/{thread_id}/answers/text", json={"question_id": question_id, "answer": ANSWER})
    again = client.post(f"/interviews/{thread_id}/answers/text", json={"question_id": question_id, "answer": ANSWER})
    assert again.status_code == 409


def test_report_before_finish_returns_409(client):
    thread_id = _start(client).json()["thread_id"]
    assert client.get(f"/interviews/{thread_id}/report").status_code == 409


def test_unknown_interview_returns_404(client):
    assert client.get("/interviews/does-not-exist").status_code == 404


def test_invalid_requests_are_rejected(client):
    assert _start(client, topics=["Kubernetes"]).status_code == 422
    assert _start(client, duration_minutes=20).status_code == 422
    assert _start(client, mode="resume").status_code == 422  # resume mode must not send topics
    assert _start(client, mode="resume", topics=[]).status_code == 400  # no resume_id
    assert _start(client, mode="resume", topics=[], resume_id="missing").status_code == 400

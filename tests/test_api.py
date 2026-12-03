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


# ---------------------------------------------------------------- voice endpoints
from backend.schemas import TranscriptionResult  # noqa: E402
from backend.services import speech_to_text, text_to_speech  # noqa: E402


def _fake_transcription(calls, text="Spoken answer about decorators wrapping functions."):
    def fake(audio, model_size=None, context=""):
        calls.append({"audio": audio, "model": model_size, "context": context})
        if audio == b"silence":
            raise speech_to_text.SpeechToTextError("No speech was detected in the recording.")
        return TranscriptionResult(text=text, language="en", audio_seconds=4.0, processing_seconds=0.3,
                                   model=model_size or "base")
    return fake


def test_question_audio_is_generated_once_and_cached(client, monkeypatch):
    calls = []
    monkeypatch.setattr(text_to_speech, "synthesize_speech", lambda text: calls.append(text) or b"ID3-fake-mp3")
    started = _start(client).json()
    url = f"/interviews/{started['thread_id']}/questions/{started['question']['question_id']}/audio"
    first, second = client.get(url), client.get(url)
    assert first.status_code == 200 and first.headers["content-type"] == "audio/mpeg"
    assert second.content == b"ID3-fake-mp3"
    assert calls == [started["question"]["text"]]  # Edge TTS called once


def test_question_audio_falls_back_to_204_when_tts_fails(client, monkeypatch):
    monkeypatch.setattr(text_to_speech, "synthesize_speech", lambda text: None)
    started = _start(client).json()
    response = client.get(f"/interviews/{started['thread_id']}/questions/{started['question']['question_id']}/audio")
    assert response.status_code == 204
    assert client.get(f"/interviews/{started['thread_id']}/questions/unknown/audio").status_code == 404


def test_transcribe_only_does_not_submit(client, monkeypatch):
    calls = []
    monkeypatch.setattr(speech_to_text, "transcribe", _fake_transcription(calls))
    started = _start(client).json()
    response = client.post(f"/interviews/{started['thread_id']}/transcribe",
                           files={"file": ("answer.webm", b"webm-bytes", "audio/webm")}, data={"model": "small"})
    assert response.status_code == 200 and response.json()["text"].startswith("Spoken answer")
    assert calls[0]["model"] == "small" and "Topic: Python" in calls[0]["context"]
    assert client.get(f"/interviews/{started['thread_id']}").json()["questions_answered"] == 0


def test_audio_answer_is_transcribed_then_resumes_the_graph(client, monkeypatch):
    calls = []
    monkeypatch.setattr(speech_to_text, "transcribe", _fake_transcription(calls))
    started = _start(client).json()
    response = client.post(f"/interviews/{started['thread_id']}/answers/audio",
                           files={"file": ("answer.webm", b"webm-bytes", "audio/webm")},
                           data={"question_id": started["question"]["question_id"]})
    assert response.status_code == 200
    body = response.json()
    assert body["transcription"]["text"].startswith("Spoken answer")
    assert body["interview"]["questions_answered"] == 1
    state = client.app.state.graph.get_state({"configurable": {"thread_id": started["thread_id"]}}).values
    assert state["qa_history"][0]["input_type"] == "audio"
    assert state["qa_history"][0]["answer"].startswith("Spoken answer")


def test_audio_answer_errors(client, monkeypatch):
    calls = []
    monkeypatch.setattr(speech_to_text, "transcribe", _fake_transcription(calls))
    started = _start(client).json()
    url = f"/interviews/{started['thread_id']}/answers/audio"
    silent = client.post(url, files={"file": ("a.webm", b"silence", "audio/webm")},
                         data={"question_id": started["question"]["question_id"]})
    assert silent.status_code == 422 and "type your answer" in silent.json()["detail"]
    stale = client.post(url, files={"file": ("a.webm", b"audio", "audio/webm")}, data={"question_id": "old"})
    assert stale.status_code == 409
    assert len(calls) == 1  # the stale request was rejected before spending time on transcription


def test_corrected_transcript_can_be_submitted_as_audio_answer(client):
    started = _start(client).json()
    response = client.post(f"/interviews/{started['thread_id']}/answers/text",
                           json={"question_id": started["question"]["question_id"], "answer": ANSWER,
                                 "input_type": "audio"})
    assert response.status_code == 200
    state = client.app.state.graph.get_state({"configurable": {"thread_id": started["thread_id"]}}).values
    assert state["qa_history"][0]["input_type"] == "audio"


def test_metrics_endpoint_reports_node_and_turn_timings(client):
    client.post("/metrics/reset")
    started = _start(client).json()
    client.post(f"/interviews/{started['thread_id']}/answers/text",
                json={"question_id": started["question"]["question_id"], "answer": ANSWER})
    timings = client.get("/metrics").json()["timings"]
    assert timings["turn"]["start_interview"]["count"] == 1
    assert timings["turn"]["answer_text"]["count"] == 1
    assert {"planner_node", "question_node", "evaluator_node", "manager_node"} <= set(timings["node"])

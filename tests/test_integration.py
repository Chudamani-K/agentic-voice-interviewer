"""Live end-to-end integration test: the real app, real LLM providers, real RAG index,
real Edge TTS and real Faster-Whisper. Uses free-tier quota (~25 LLM calls), takes a few minutes.

    pytest -m live tests/test_integration.py
"""

import uuid

import pytest
from fastapi.testclient import TestClient

from backend.database.connection import set_pool
from backend.services import text_to_speech

pytestmark = [pytest.mark.live, pytest.mark.uses_knowledge_base, pytest.mark.uses_real_embeddings]

ANSWERS = [
    "Chunking splits documents into smaller pieces because embedding models and LLMs have input limits. Small chunks "
    "give precise retrieval but lose context, large chunks keep context but dilute the embedding. I use some overlap "
    "and tune the size by measuring retrieval hit rate.",
    "Embeddings turn text into vectors so similar meanings are close together, and retrieval finds the nearest chunks "
    "to the embedded question with cosine similarity.",
    "I am not sure about this one.",
]


@pytest.fixture
def live_client(db_pool, monkeypatch):
    monkeypatch.setenv("PREFETCH_QUESTION_AUDIO", "true")
    from backend.main import app

    with TestClient(app) as client:
        yield client
    set_pool(db_pool)


def test_full_voice_and_text_interview_end_to_end(live_client):
    client = live_client
    candidate = f"integration-{uuid.uuid4().hex[:8]}"
    client.post("/metrics/reset")

    status = client.post("/interviews", json={"candidate_id": candidate, "topics": ["RAG"], "difficulty": "medium",
                                              "duration_minutes": 15}).json()
    assert status["status"] == "waiting_for_answer"
    assert status["question"]["sources"], "questions should be grounded in the documentation"

    turn = 0
    while status["status"] == "waiting_for_answer" and turn < 16:
        question = status["question"]
        audio = client.get(f"/interviews/{status['thread_id']}/questions/{question['question_id']}/audio")
        assert audio.status_code in (200, 204)  # 204 = Edge TTS unavailable, text-only fallback

        answer = ANSWERS[turn % len(ANSWERS)]
        if turn == 1:  # one spoken answer: synthesised speech -> /answers/audio -> Whisper -> graph
            spoken = text_to_speech.synthesize_speech(answer, voice="en-IN-NeerjaNeural")
            assert spoken, "Edge TTS is needed to synthesise the spoken answer"
            response = client.post(f"/interviews/{status['thread_id']}/answers/audio",
                                   files={"file": ("answer.mp3", spoken, "audio/mpeg")},
                                   data={"question_id": question["question_id"]})
            assert response.status_code == 200, response.text
            body = response.json()
            assert "embedding" in body["transcription"]["text"].lower()
            status = body["interview"]
        else:
            status = client.post(f"/interviews/{status['thread_id']}/answers/text",
                                 json={"question_id": question["question_id"], "answer": answer}).json()
        assert status["status"] in ("waiting_for_answer", "completed"), status.get("error")
        assert 0 <= status["last_evaluation"]["overall_score"] <= 10
        turn += 1

    assert status["status"] == "completed"
    report = status["report"]
    assert report["topic_scores"][0]["topic"] == "RAG"
    assert report["summary"] and report["recommended_learning_topics"]

    detail = client.get(f"/candidates/{candidate}/interviews/{status['thread_id']}").json()
    assert len(detail["questions"]) == status["questions_answered"]
    assert any(item["input_type"] == "audio" for item in detail["questions"])

    measured = client.get("/metrics").json()
    assert measured["llm"]["total"]["calls"] >= status["questions_answered"] * 2  # question + evaluation per turn
    assert measured["timings"]["speech_to_text"]["whisper_base"]["count"] == 1

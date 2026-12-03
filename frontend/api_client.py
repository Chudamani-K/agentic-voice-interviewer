"""Small wrapper around the FastAPI backend so pages don't repeat HTTP code."""

import os
from urllib.parse import quote

import requests

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
TIMEOUT_SECONDS = 180  # an answer triggers evaluation + next question (several LLM calls)


class BackendError(Exception):
    pass


def _request(method: str, path: str, **kwargs) -> dict:
    try:
        response = requests.request(method, f"{BACKEND_URL}{path}", timeout=TIMEOUT_SECONDS, **kwargs)
    except requests.RequestException as error:
        raise BackendError(f"Cannot reach the backend at {BACKEND_URL}. Is it running?") from error
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise BackendError(f"{response.status_code}: {detail}")
    return response.json()


def health() -> bool:
    try:
        return requests.get(f"{BACKEND_URL}/health", timeout=3).json().get("status") == "ok"
    except (requests.RequestException, ValueError):
        return False


def get_options() -> dict:
    return _request("GET", "/interviews/options")


def start_interview(candidate_id: str, topics: list[str], difficulty: str, duration_minutes: int) -> dict:
    body = {"candidate_id": candidate_id, "mode": "topic", "topics": topics,
            "difficulty": difficulty, "duration_minutes": duration_minutes}
    return _request("POST", "/interviews", json=body)


def upload_resume(candidate_id: str, pdf_bytes: bytes, filename: str, job_description: str = "") -> dict:
    return _request("POST", "/resumes", files={"file": (filename, pdf_bytes, "application/pdf")},
                    data={"candidate_id": candidate_id, "job_description": job_description})


def start_resume_interview(candidate_id: str, resume_id: str, duration_minutes: int) -> dict:
    body = {"candidate_id": candidate_id, "mode": "resume", "resume_id": resume_id,
            "duration_minutes": duration_minutes}
    return _request("POST", "/interviews", json=body)


def get_question_audio(thread_id: str, question_id: str) -> bytes | None:
    """The spoken question (MP3), or None when text-to-speech is unavailable."""
    try:
        response = requests.get(f"{BACKEND_URL}/interviews/{thread_id}/questions/{question_id}/audio", timeout=60)
    except requests.RequestException:
        return None
    return response.content if response.status_code == 200 else None


def transcribe(thread_id: str, audio: bytes, mime: str, model: str) -> dict:
    extension = "ogg" if "ogg" in mime else "mp4" if "mp4" in mime else "webm"
    return _request("POST", f"/interviews/{thread_id}/transcribe",
                    files={"file": (f"answer.{extension}", audio, mime or "audio/webm")}, data={"model": model})


def get_interview(thread_id: str) -> dict:
    return _request("GET", f"/interviews/{thread_id}")


def submit_text_answer(thread_id: str, question_id: str, answer: str, input_type: str = "text") -> dict:
    return _request("POST", f"/interviews/{thread_id}/answers/text",
                    json={"question_id": question_id, "answer": answer, "input_type": input_type})


def get_history(candidate_id: str) -> list[dict]:
    return _request("GET", f"/candidates/{quote(candidate_id, safe='')}/interviews")


def get_progress(candidate_id: str) -> dict:
    return _request("GET", f"/candidates/{quote(candidate_id, safe='')}/progress")


def get_interview_detail(candidate_id: str, interview_id: str) -> dict:
    return _request("GET", f"/candidates/{quote(candidate_id, safe='')}/interviews/{interview_id}")


def retry(thread_id: str) -> dict:
    return _request("POST", f"/interviews/{thread_id}/retry")

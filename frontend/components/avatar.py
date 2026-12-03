"""The interview stage: animated interviewer avatar + question + push-to-talk microphone.

This is a small Streamlit *custom component* written in plain HTML/CSS/JavaScript
(folder `interview_stage/`). No React and no build step: the JS talks to Streamlit
with the same window.postMessage protocol the official component library uses.

Why one component for avatar, audio and microphone:
- Streamlit's Python code cannot see when audio finishes or animate anything, so
  the <audio> element and the avatar live together and the browser's own audio
  events drive the animation (the mouth follows the actual sound level).
- Recording needs the browser's MediaRecorder; the component records, draws the
  live waveform and sends the finished recording back to Python as base64.
- The iframe stays mounted between Streamlit reruns, so the avatar and the
  recording state do not flicker or restart.

Data flow:
    Python -> component (args): question, its TTS audio, progress / follow-up / feedback
              labels (header), and the result of the last browser event (answer_state)
    component -> Python (return value): one event at a time, e.g.
        {"event_id": "...", "type": "audio", "audio_b64": "...", "mime": "audio/webm"}
        {"event_id": "...", "type": "submit", "answer": "...", "source": "voice" | "typed"}
        {"event_id": "...", "type": "model", "model": "small"}
"""

import base64
from pathlib import Path

import streamlit.components.v1 as components

_COMPONENT_DIR = Path(__file__).parent / "interview_stage"
_interview_stage = components.declare_component("interview_stage", path=str(_COMPONENT_DIR))


def render_interview_stage(
    *,
    question_id: str,
    question_text: str,
    question_audio: bytes | None,
    answer_state: dict | None,
    header: dict,
    whisper_model: str = "base",
    key: str = "interview_stage",
) -> dict | None:
    """Draw the interview stage and return the latest event from the browser (or None).

    question_audio: MP3 from Edge TTS, or None (the avatar stays silent and the
        question is still shown as text).
    answer_state: what Python knows about the current answer, e.g.
        {"event_id": ..., "status": "transcribed", "transcript": ..., "seconds": 1.2, "model": "base"},
        {"event_id": ..., "status": "error", "message": ...} (transcription failed) or
        {"event_id": ..., "status": "submit_failed", "message": ...} (answer not accepted).
    header: labels, e.g. {"title", "progress", "question_meta", "finished", "elapsed_seconds",
        "tags": [{"text", "kind": "follow-up" | "project" | ""}], "decision": str,
        "last_feedback": {"score", "text"}}.
    """
    audio_b64 = base64.b64encode(question_audio).decode("ascii") if question_audio else None
    return _interview_stage(
        question_id=question_id,
        question_text=question_text,
        audio_b64=audio_b64,
        answer_state=answer_state,
        header=header,
        whisper_model=whisper_model,
        key=key,
        default=None,
    )

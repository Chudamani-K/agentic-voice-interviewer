"""TEMPORARY voice/avatar proof of concept (Phase 1b). Replaced by the real interview page in Phase 7.

Run from the project root:
    .venv\\Scripts\\python.exe -m streamlit run spikes/voice_poc.py --server.port 8502

A one-screen AI interview demo: Ava asks a few fixed sample questions (Edge TTS),
you answer by push-to-talk (Faster-Whisper) or by typing, check the transcript and
submit. It calls the voice services directly and does NOT use the interview graph;
connecting voice to the real LangGraph interview is Phase 7.
"""

import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # spike only: import backend/ and frontend/

import streamlit as st  # noqa: E402

from backend.services import speech_to_text, text_to_speech  # noqa: E402
from frontend.components.avatar import render_interview_stage  # noqa: E402

DEMO_QUESTIONS = [
    ("Python", "Can you explain how Python decorators work, and when you would use one in a real project?"),
    ("RAG", "In a retrieval augmented generation system, why does the chunk size matter, and how would you choose it?"),
    ("FastAPI", "How does dependency injection work in FastAPI, and what problem does it solve?"),
]
CLOSING_TEXT = "That's the end of this demo. Thank you! In the real interview, I would now prepare your report."

st.set_page_config(page_title="AI Interview · Voice demo", page_icon="🎙️", layout="wide",
                   initial_sidebar_state="collapsed")
# Remove Streamlit's page padding, header and footer so the stage fills the window.
st.markdown(
    """<style>
      header, footer, [data-testid="stToolbar"], [data-testid="stSidebarCollapsedControl"] {display: none !important;}
      .block-container {padding: 0 !important; max-width: 100% !important;}
      [data-testid="stAppViewContainer"], .stApp {background: #0b1020;}
      [data-testid="stMainBlockContainer"] {padding: 0 !important;}
      iframe {display: block;}
    </style>""",
    unsafe_allow_html=True,
)

state = st.session_state
state.setdefault("question_index", 0)
state.setdefault("answer_state", None)
state.setdefault("handled_events", set())
state.setdefault("submitted_answers", [])
state.setdefault("whisper_model", "base")
state.setdefault("tts_cache", {})


@st.cache_data(show_spinner=False, max_entries=20)
def speak(text: str) -> bytes | None:
    """Edge TTS audio for a text (cached so reruns do not call the service again)."""
    return text_to_speech.synthesize_speech(text)


# ---------------------------------------------------------------- current question
finished = state.question_index >= len(DEMO_QUESTIONS)
if finished:
    question_id, topic, question_text = "closing", "", CLOSING_TEXT
else:
    topic, question_text = DEMO_QUESTIONS[state.question_index]
    question_id = f"demo-{state.question_index}"

event = render_interview_stage(
    question_id=question_id,
    question_text=question_text,
    question_audio=speak(question_text),
    answer_state=state.answer_state,
    header={
        "title": "AI Technical Interview · Voice demo",
        "progress": "Demo complete" if finished else f"Question {state.question_index + 1} of {len(DEMO_QUESTIONS)}",
        "question_meta": topic,
        "finished": finished,
    },
    whisper_model=state.whisper_model,
)

# ---------------------------------------------------------------- handle one browser event
# The component keeps returning its last value on every rerun, so each event is handled once.
if event and event.get("event_id") not in state.handled_events:
    state.handled_events.add(event["event_id"])
    kind = event.get("type")

    if kind == "audio":
        try:
            result = speech_to_text.transcribe(base64.b64decode(event["audio_b64"]), state.whisper_model)
            state.answer_state = {
                "event_id": event["event_id"], "status": "transcribed", "transcript": result.text,
                "seconds": result.processing_seconds, "model": state.whisper_model,
            }
        except speech_to_text.SpeechToTextError as error:
            state.answer_state = {"event_id": event["event_id"], "status": "error",
                                  "message": f"{error} Try again, or type your answer."}
        st.rerun()

    elif kind == "submit":
        state.submitted_answers.append({"question": question_text, "answer": event["answer"], "source": event["source"]})
        state.question_index += 1
        state.answer_state = None
        st.rerun()

    elif kind == "model":
        state.whisper_model = event["model"] if event["model"] in ("base", "small") else "base"
        st.rerun()

    elif kind == "restart":
        state.question_index = 0
        state.answer_state = None
        state.submitted_answers = []
        st.rerun()

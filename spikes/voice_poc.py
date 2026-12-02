"""TEMPORARY voice/avatar proof of concept (Phase 1b). Deleted in Phase 7.

Run from the project root:  streamlit run spikes/voice_poc.py --server.port 8502

Checks three things before we build on them:
  1. Edge TTS audio + avatar: does autoplay work and does the animation stop with the audio?
  2. st.audio_input: can we record from the microphone?
  3. Faster-Whisper base vs small: how long does transcription take on this CPU?

It calls the backend services directly (no API) because it is only a spike.
"""

import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # spike only: import backend/ and frontend/

import streamlit as st  # noqa: E402

from backend.services import speech_to_text, text_to_speech  # noqa: E402
from frontend.components.avatar import render_avatar  # noqa: E402

st.set_page_config(page_title="Voice POC", page_icon="🎙️")
st.title("Voice + avatar proof of concept")

# ---------------------------------------------------------------- 1. TTS + avatar
st.header("1. Interviewer speaks")
text = st.text_area(
    "Question to speak",
    "Can you explain how Python decorators work, and give an example of when you would use one?",
)
if st.button("Generate speech"):
    started = time.perf_counter()
    audio = text_to_speech.synthesize_speech(text)
    st.session_state.tts = {"audio": audio, "id": str(uuid.uuid4()), "seconds": time.perf_counter() - started}

tts = st.session_state.get("tts")
if tts:
    if tts["audio"]:
        st.caption(f"Edge TTS took {tts['seconds']:.1f} s, {len(tts['audio']) // 1024} KB MP3")
    else:
        st.warning("Edge TTS unavailable: the interview would continue with text only.")
    render_avatar(tts["audio"], tts["id"])
else:
    render_avatar(None, "idle", no_audio_text="Waiting")

# ---------------------------------------------------------------- 2+3. Mic + Whisper
st.header("2. Candidate answers")
recording = st.audio_input("Record your answer")
model_size = st.radio("Whisper model", ["base", "small"], horizontal=True)
if recording is not None and st.button("Transcribe"):
    with st.spinner(f"Transcribing with {model_size}..."):
        try:
            load_started = time.perf_counter()
            speech_to_text.get_model(model_size)  # first call loads (and may download) the model
            load_seconds = time.perf_counter() - load_started
            result = speech_to_text.transcribe(recording.getvalue(), model_size)
            st.success(result.text)
            st.caption(
                f"Audio {result.audio_seconds} s · transcription {result.processing_seconds} s · "
                f"model load {load_seconds:.1f} s (only on first use)"
            )
        except speech_to_text.SpeechToTextError as error:
            st.error(f"{error} You can type the answer instead.")

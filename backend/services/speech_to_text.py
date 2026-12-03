"""Speech-to-text with Faster-Whisper, running locally on the CPU (int8).

- No API key and no per-call quota; speed depends on this machine's CPU.
- Models are loaded once per size and reused (loading takes seconds).
- The first load downloads the model from Hugging Face (base ~145 MB, small ~480 MB).
- Faster-Whisper decodes WAV/MP3/WebM itself (via PyAV), so ffmpeg is not needed.
- A short vocabulary hint (Whisper's initial_prompt) teaches it how technical terms are
  spelled ("FastAPI", not "Fast API"). Transcription stays outside the LangGraph graph:
  the API transcribes first, then resumes the graph with the text.
- One transcription runs at a time: it is CPU-bound, and parallel runs would only slow
  each other down on a laptop CPU.
"""

import io
import logging
import threading
import time
from functools import lru_cache

from faster_whisper import WhisperModel

from backend.config import get_settings
from backend.schemas import TranscriptionResult
from backend.services import metrics

logger = logging.getLogger("speech_to_text")


# Spellings Whisper often gets wrong in this domain.
TECH_VOCABULARY = (
    "FastAPI, Pydantic, LangGraph, LangChain, RAG, ChromaDB, FAISS, embeddings, scikit-learn, "
    "PyTorch, Depends, async def, await, asyncio, StateGraph, checkpointer, cross-validation"
)

_transcription_lock = threading.Lock()


class SpeechToTextError(Exception):
    """Audio could not be transcribed (empty, corrupt, or no speech)."""


@lru_cache(maxsize=2)
def get_model(model_size: str) -> WhisperModel:
    started = time.perf_counter()
    model = WhisperModel(model_size, device="cpu", compute_type=get_settings().whisper_compute_type)
    logger.info("whisper_model_loaded size=%s duration_ms=%d", model_size, (time.perf_counter() - started) * 1000)
    return model


def transcribe(audio_bytes: bytes, model_size: str | None = None, context: str = "") -> TranscriptionResult:
    """Transcribe a recording. `context` (e.g. the question's topic and concept) is added to the
    vocabulary hint."""
    settings = get_settings()
    model_size = model_size or settings.whisper_model
    if not audio_bytes:
        raise SpeechToTextError("The recording is empty.")

    model = get_model(model_size)
    hint = f"Technical interview answer. {context} Terms: {TECH_VOCABULARY}."
    with _transcription_lock:
        started = time.perf_counter()
        try:
            segments, info = model.transcribe(
                io.BytesIO(audio_bytes),
                language="en",
                beam_size=settings.whisper_beam_size,
                vad_filter=True,  # skip silence at the start/end and long pauses
                initial_prompt=hint,
            )
            # `segments` is a generator: transcription actually happens while joining.
            text = " ".join(segment.text.strip() for segment in segments).strip()
        except Exception as error:  # PyAV decode errors, corrupt uploads
            logger.warning("stt_failed error=%s: %s", type(error).__name__, str(error)[:200])
            raise SpeechToTextError("The recording could not be decoded.") from error

    processing_seconds = round(time.perf_counter() - started, 2)
    metrics.record("speech_to_text", f"whisper_{model_size}", processing_seconds * 1000)
    logger.info(
        "stt_ok model=%s audio_s=%.1f processing_s=%.2f", model_size, info.duration, processing_seconds
    )
    if not text:
        raise SpeechToTextError("No speech was detected in the recording.")
    return TranscriptionResult(
        text=text,
        language=info.language,
        audio_seconds=round(info.duration, 1),
        processing_seconds=processing_seconds,
        model=model_size,
    )

"""Text-to-speech with Edge TTS (Microsoft's online neural voices, no API key).

Edge TTS needs an internet connection and is not guaranteed to be available.
So this service never raises: on any failure it returns None, and the
interview continues with the question shown as text only.
"""

import asyncio
import logging
import time

import edge_tts

from backend.config import get_settings
from backend.services import metrics

logger = logging.getLogger("text_to_speech")

TTS_TIMEOUT_SECONDS = 20


async def _synthesize(text: str, voice: str) -> bytes:
    communicate = edge_tts.Communicate(text, voice)
    audio = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio.extend(chunk["data"])
    return bytes(audio)


def synthesize_speech(text: str, voice: str | None = None) -> bytes | None:
    """Return MP3 audio for `text`, or None if Edge TTS is unavailable."""
    if not text.strip():
        return None
    voice = voice or get_settings().tts_voice
    started = time.perf_counter()
    try:
        # edge-tts is async; asyncio.run gives it a fresh event loop. This is safe here
        # because we are called from sync code (FastAPI thread pool / Streamlit script).
        audio = asyncio.run(asyncio.wait_for(_synthesize(text, voice), TTS_TIMEOUT_SECONDS))
    except Exception as error:  # network errors, service changes, timeouts, bad voice name
        logger.warning("tts_failed voice=%s error=%s: %s", voice, type(error).__name__, str(error)[:200])
        return None
    if not audio:
        logger.warning("tts_failed voice=%s error=empty audio", voice)
        return None
    metrics.record("text_to_speech", "edge_tts", (time.perf_counter() - started) * 1000)
    logger.info("tts_ok chars=%d bytes=%d duration_ms=%d", len(text), len(audio), (time.perf_counter() - started) * 1000)
    return audio

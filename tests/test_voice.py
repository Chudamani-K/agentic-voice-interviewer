"""Tests for the voice services (Phase 1b).

STT tests run the real local Faster-Whisper `base` model (downloaded on first use).
Tests that need Microsoft's online Edge TTS service are marked `live`.
"""

import io
import wave

import pytest

from backend.services import speech_to_text, text_to_speech
from backend.services.speech_to_text import SpeechToTextError


def _silent_wav(seconds: float = 1.0) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * int(16000 * seconds))
    return buffer.getvalue()


def test_empty_recording_is_rejected():
    with pytest.raises(SpeechToTextError, match="empty"):
        speech_to_text.transcribe(b"")


def test_corrupt_recording_is_rejected():
    with pytest.raises(SpeechToTextError, match="decoded"):
        speech_to_text.transcribe(b"this is not audio" * 100, "base")


def test_silence_gives_no_speech_error():
    with pytest.raises(SpeechToTextError, match="No speech"):
        speech_to_text.transcribe(_silent_wav(2), "base")


def test_model_is_loaded_once():
    assert speech_to_text.get_model("base") is speech_to_text.get_model("base")


def test_tts_failure_returns_none(monkeypatch):
    async def broken(text, voice):
        raise ConnectionError("no internet")

    monkeypatch.setattr(text_to_speech, "_synthesize", broken)
    assert text_to_speech.synthesize_speech("Hello") is None


def test_tts_empty_text_returns_none():
    assert text_to_speech.synthesize_speech("   ") is None


@pytest.mark.live
def test_live_tts_to_stt_round_trip():
    sentence = "A Python generator uses the yield keyword to produce values lazily."
    audio = text_to_speech.synthesize_speech(sentence)
    assert audio, "Edge TTS returned no audio"
    result = speech_to_text.transcribe(audio, "base")
    assert "generator" in result.text.lower() and "yield" in result.text.lower()


def test_question_audio_is_synthesized_once_even_when_requested_concurrently(monkeypatch):
    import threading
    import time

    from backend.services import interview_service

    calls = []

    def slow_tts(text):
        calls.append(text)
        time.sleep(0.3)
        return b"mp3"

    monkeypatch.setattr(text_to_speech, "synthesize_speech", slow_tts)
    results = []
    threads = [threading.Thread(target=lambda: results.append(interview_service._synthesize_once("q-concurrent", "Hi?")))
               for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert calls == ["Hi?"] and results == [b"mp3"] * 3

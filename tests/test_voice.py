"""Phase 3: bilingual voice pipeline — STT via (mocked) Gemini audio input, TTS via (mocked) edge-tts."""
from __future__ import annotations

import asyncio
import io
import wave
from collections.abc import AsyncIterator
from typing import Any

import aiohttp
import edge_tts
import pytest
from google.genai import types

from conftest import FakeLLM
from src.rag.llm import LLMQuotaError
from src.voice.audio_handler import (
    STT_PROMPT, TRANSCRIPTION_SCHEMA, VOICES, AudioError, SpeechToText, TextToSpeech, clean_for_speech,
    resolve_audio_mime, sniff_audio_mime, voice_for,
)


def wav_bytes(seconds: float = 0.2, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    return buf.getvalue()


def transcription_llm(transcript: str, language: str = "en", no_speech: bool = False) -> FakeLLM:
    return FakeLLM({"transcript": transcript, "language": language, "no_speech": no_speech})


class FakeCommunicate:
    """Stand-in for edge_tts.Communicate: records its arguments and streams canned chunks (or fails)."""

    instances: list["FakeCommunicate"] = []

    def __init__(self, text: str, voice: str, *, chunks: list[dict[str, Any]] | None = None,
                 error: Exception | None = None, delay_s: float = 0.0, **kwargs: Any) -> None:
        self.text, self.voice, self.kwargs = text, voice, kwargs
        self.chunks = chunks if chunks is not None else [
            {"type": "SentenceBoundary", "offset": 0.0, "duration": 1.0, "text": text},
            {"type": "audio", "data": b"ID3\x04part1-"},
            {"type": "audio", "data": b"part2"},
        ]
        self.error, self.delay_s = error, delay_s
        FakeCommunicate.instances.append(self)

    async def stream(self) -> AsyncIterator[dict[str, Any]]:
        for chunk in self.chunks:
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
            if self.error is not None:
                raise self.error
            yield chunk


def factory(**overrides: Any):
    FakeCommunicate.instances = []
    return lambda text, voice, **kw: FakeCommunicate(text, voice, **(kw | overrides))


# ----------------------------------------------------------------------------- markdown cleanup for speech

@pytest.mark.parametrize("markdown,spoken", [
    ("**Diarrhea** is common [S1].", "Diarrhea is common."),
    ("## Side effects\n- Nausea [S2]\n- Rash [S1, S3]", "Side effects. Nausea. Rash."),
    ("1. Take with food [S1][S4]\n2) Avoid alcohol", "Take with food. Avoid alcohol."),
    ("*Rarely*, __severe__ reactions occur [S12].", "Rarely, severe reactions occur."),
    ("See [the leaflet](https://fda.gov/x) or https://example.com now.", "See the leaflet or now."),
    ("Use `drug_interactions` data.", "Use drug_interactions data."),
    ("> Ask your pharmacist.\n---", "Ask your pharmacist."),
    ("| Dose | Max |\n|---|---|\n| 500 mg | 4 g |", "Dose, Max. 500 mg, 4 g."),
    ("Is it safe?", "Is it safe?"),
    ("### **الآثار الجانبية**\n- الإسهال [S1]\n- الغثيان [S2، S3]", "الآثار الجانبية. الإسهال. الغثيان."),
    ("هل **كتافلام** آمن أثناء الحمل؟ [S1]", "هل كتافلام آمن أثناء الحمل؟"),
])
def test_clean_for_speech(markdown: str, spoken: str) -> None:
    assert clean_for_speech(markdown) == spoken


def test_clean_for_speech_leaves_no_markup_in_a_realistic_answer() -> None:
    answer = (
        "### Augmentin — main side effects\n\n"
        "According to the leaflet [S1]:\n\n"
        "* **Diarrhea** (most common) [S1]\n"
        "* _Nausea_, vomiting and **skin rashes** [S2][S3]\n"
        "* Vaginal *candidiasis* [S2]\n\n"
        "**Stop** the medicine and call a doctor if severe diarrhea occurs [S4].\n"
    )
    spoken = clean_for_speech(answer)
    for mark in ("*", "#", "[S", "]", "_N", "`", "|"):
        assert mark not in spoken
    assert spoken.startswith("Augmentin — main side effects. According to the leaflet:")
    assert "Diarrhea (most common). Nausea, vomiting and skin rashes." in spoken


def test_snake_case_words_survive_cleanup() -> None:
    assert "amoxicillin_clavulanate" in clean_for_speech("Indexed as amoxicillin_clavulanate [S1].")


# ----------------------------------------------------------------------------- text-to-speech

@pytest.mark.parametrize("text,language,voice", [
    ("ما هي جرعة البنادول؟", None, "ar-EG-SalmaNeural"),
    ("هل الـ Nexium آمن؟", None, "ar-EG-SalmaNeural"),
    ("What is the dose of Panadol?", None, "en-US-AriaNeural"),
    ("Panadol", "ar", "ar-EG-SalmaNeural"),
    ("بانادول", "en", "en-US-AriaNeural"),
])
def test_voice_selection(text: str, language: str | None, voice: str) -> None:
    assert TextToSpeech(communicate_factory=factory()).prepare(text, language)[1] == voice


def test_voice_for_defaults_to_english() -> None:
    assert voice_for("ar") == VOICES["ar"] == "ar-EG-SalmaNeural"
    assert voice_for("fr") == VOICES["en"] == "en-US-AriaNeural"


def test_tts_synthesizes_clean_text_with_the_arabic_voice() -> None:
    tts = TextToSpeech(communicate_factory=factory())
    audio = tts.synthesize("## الجرعة\n- **قرصان** كل ٦ ساعات [S1]", "ar")
    assert audio == b"ID3\x04part1-part2"  # only audio chunks are kept, boundary events are ignored
    call = FakeCommunicate.instances[-1]
    assert call.voice == "ar-EG-SalmaNeural"
    assert call.text == "الجرعة. قرصان كل ٦ ساعات."
    assert call.kwargs["connect_timeout"] and call.kwargs["receive_timeout"]


def test_tts_uses_english_voice_for_english_answers() -> None:
    tts = TextToSpeech(communicate_factory=factory())
    assert tts.synthesize("The most common side effect is **diarrhea** [S1].", "en")
    assert FakeCommunicate.instances[-1].voice == "en-US-AriaNeural"
    assert FakeCommunicate.instances[-1].text == "The most common side effect is diarrhea."


@pytest.mark.parametrize("error", [
    aiohttp.ClientConnectionError("network down"),
    edge_tts.exceptions.NoAudioReceived("no audio"),
    edge_tts.exceptions.WebSocketError("handshake failed"),
    OSError("DNS failure"),
])
def test_tts_network_errors_return_none(error: Exception) -> None:
    assert TextToSpeech(communicate_factory=factory(error=error)).synthesize("Hello there.", "en") is None


def test_tts_factory_failure_returns_none() -> None:
    def broken(*_: Any, **__: Any) -> FakeCommunicate:
        raise ValueError("invalid voice")

    assert TextToSpeech(communicate_factory=broken).synthesize("Hello there.", "en") is None


def test_tts_timeout_returns_none() -> None:
    tts = TextToSpeech(timeout_s=0.05, communicate_factory=factory(delay_s=0.5))
    assert tts.synthesize("Hello there.", "en") is None


def test_tts_no_audio_chunks_returns_none() -> None:
    assert TextToSpeech(communicate_factory=factory(chunks=[])).synthesize("Hello.", "en") is None


def test_tts_skips_empty_text_without_calling_the_service() -> None:
    tts = TextToSpeech(communicate_factory=factory())
    assert tts.synthesize("[S1] **  ** ---", "en") is None
    assert FakeCommunicate.instances == []


def test_tts_truncates_long_answers_at_a_sentence_boundary() -> None:
    tts = TextToSpeech(max_chars=120, communicate_factory=factory())
    tts.synthesize(" ".join(f"Sentence number {i} is here [S1]." for i in range(40)), "en")
    spoken = FakeCommunicate.instances[-1].text
    assert len(spoken) <= 125 and spoken.endswith(".")


def test_tts_sync_wrapper_works_inside_a_running_event_loop() -> None:
    tts = TextToSpeech(communicate_factory=factory())

    async def inside_loop() -> bytes | None:
        return tts.synthesize("Hello from a coroutine.", "en")

    assert asyncio.run(inside_loop()) == b"ID3\x04part1-part2"


def test_tts_async_api() -> None:
    tts = TextToSpeech(communicate_factory=factory())
    assert asyncio.run(tts.asynthesize("Async hello.", "en")) == b"ID3\x04part1-part2"


# ----------------------------------------------------------------------------- speech-to-text

def test_stt_sends_audio_to_gemini_and_returns_english_transcript() -> None:
    llm = transcription_llm("  What are the main side effects   of Augmentin? ")
    t = SpeechToText(llm).transcribe(wav_bytes(), "question.wav", "audio/wav")
    assert t.text == "What are the main side effects of Augmentin?"
    assert t.language == "en" and t.mime_type == "audio/wav"

    call = llm.calls[-1]
    assert call["system"] == STT_PROMPT and "NEVER translate" in call["system"]
    assert call["schema"] is TRANSCRIPTION_SCHEMA
    audio_parts = [p for p in call["parts"] if isinstance(p, types.Part)]
    assert len(audio_parts) == 1
    assert audio_parts[0].inline_data.mime_type == "audio/wav"
    assert audio_parts[0].inline_data.data == wav_bytes()


@pytest.mark.parametrize("transcript,language", [
    ("عندي صداع شديد ودوخة آخد دواء إيه؟", "ar"),       # Egyptian colloquial
    ("ما هي الآثار الجانبية للأوجمنتين؟", "ar"),          # MSA
    ("هل الـ Concor آمن مع البروفين؟", "ar"),             # Latin brand inside Arabic speech
    ("Is Concor safe with Brufen?", "en"),
])
def test_stt_detects_language_from_the_transcript(transcript: str, language: str) -> None:
    # the model's own language label is ignored in favour of the project's detector on the transcript
    t = SpeechToText(transcription_llm(transcript, language="en" if language == "ar" else "ar")).transcribe(wav_bytes())
    assert t.text == transcript and t.language == language


def test_stt_accepts_a_lazy_llm_provider() -> None:
    calls: list[int] = []
    llm = transcription_llm("Panadol dose?")

    def provider() -> FakeLLM:
        calls.append(1)
        return llm

    stt = SpeechToText(provider)
    with pytest.raises(AudioError):
        stt.transcribe(b"")
    assert calls == []  # the Gemini client is not even created for invalid audio
    assert stt.transcribe(wav_bytes()).text == "Panadol dose?" and calls == [1]


@pytest.mark.parametrize("data,filename,content_type", [
    (b"", "q.wav", "audio/wav"),
    (b"plain text, not audio", "notes.txt", "text/plain"),
    (b"\x00" * 64, "", None),
])
def test_stt_rejects_empty_or_unsupported_audio(data: bytes, filename: str, content_type: str | None) -> None:
    llm = transcription_llm("unused")
    with pytest.raises(AudioError):
        SpeechToText(llm).transcribe(data, filename, content_type)
    assert llm.calls == []


def test_stt_rejects_oversized_audio() -> None:
    with pytest.raises(AudioError, match="too large"):
        SpeechToText(transcription_llm("x")).transcribe(b"RIFF" + b"\x00" * (11 * 1024 * 1024))


@pytest.mark.parametrize("reply", [
    {"transcript": "", "language": "en", "no_speech": True},
    {"transcript": "   ", "language": "en", "no_speech": False},
    {"transcript": "background noise", "language": "en", "no_speech": True},
])
def test_stt_no_speech_raises(reply: dict[str, Any]) -> None:
    with pytest.raises(AudioError, match="no speech"):
        SpeechToText(FakeLLM(reply)).transcribe(wav_bytes())


def test_stt_propagates_quota_errors() -> None:
    def exhausted(*_: Any) -> dict[str, Any]:
        raise LLMQuotaError("429 RESOURCE_EXHAUSTED per day")

    with pytest.raises(LLMQuotaError):
        SpeechToText(FakeLLM(exhausted)).transcribe(wav_bytes())


@pytest.mark.parametrize("data,mime", [
    (wav_bytes(), "audio/wav"),
    (b"ID3\x04\x00" + b"\x00" * 20, "audio/mp3"),
    (b"\xff\xfb\x90\x00" + b"\x00" * 20, "audio/mp3"),
    (b"OggS\x00\x02" + b"\x00" * 20, "audio/ogg"),
    (b"\x1a\x45\xdf\xa3" + b"\x00" * 20, "audio/webm"),
    (b"fLaC" + b"\x00" * 20, "audio/flac"),
    (b"hello", None),
])
def test_sniff_audio_mime(data: bytes, mime: str | None) -> None:
    assert sniff_audio_mime(data) == mime


@pytest.mark.parametrize("filename,content_type,mime", [
    ("rec.webm", None, "audio/webm"),
    ("rec.MP3", None, "audio/mp3"),
    ("blob", "audio/webm;codecs=opus", "audio/webm"),
    ("blob", "audio/mpeg", "audio/mp3"),
    ("blob", "audio/x-wav", "audio/wav"),
])
def test_resolve_audio_mime_without_magic_bytes(filename: str, content_type: str | None, mime: str) -> None:
    assert resolve_audio_mime(b"\x00" * 16, filename, content_type) == mime


def test_magic_bytes_win_over_a_wrong_extension() -> None:
    assert resolve_audio_mime(wav_bytes(), "recording.webm", "audio/webm") == "audio/wav"

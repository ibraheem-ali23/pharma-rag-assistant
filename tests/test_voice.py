"""Phase 3: bilingual voice pipeline — STT via (mocked) Gemini audio input, TTS via (mocked) edge-tts with a
(mocked) gTTS fallback. Tests marked `live` synthesize real Arabic and English speech over the network."""
from __future__ import annotations

import asyncio
import io
import math
import struct
import time
import wave
from collections.abc import AsyncIterator
from typing import Any

import aiohttp
import edge_tts
import pytest

import src.voice.audio_handler as audio_handler
from conftest import FakeLLM
from src.rag.llm import LLMQuotaError, MediaPart
from src.voice.audio_handler import (
    STT_PROMPT, TRANSCRIPTION_SCHEMA, VOICES, AudioError, GeminiTranscriber, SpeechToText, TextToSpeech, clean_for_speech,
    clean_transcript, gtts_synthesize, inspect_wav, is_mp3, resolve_audio_mime, sniff_audio_mime, validate_audio,
    voice_for,
)

FALLBACK_MP3 = b"ID3\x04gtts-fallback"


def wav_bytes(seconds: float = 1.0, rate: int = 16000, amplitude: float = 0.3, channels: int = 1,
              width: int = 2) -> bytes:
    """A 16 kHz mono PCM tone — the same format the web app encodes from the microphone."""
    buf = io.BytesIO()
    n = int(seconds * rate)
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        frames = bytearray()
        for i in range(n):
            v = amplitude * math.sin(2 * math.pi * 220 * i / rate)
            sample = struct.pack("<h", int(v * 32767)) if width == 2 else bytes([int(128 + v * 127)])
            frames += sample * channels
        w.writeframes(bytes(frames))
    return buf.getvalue()


def tts(**kwargs: Any) -> TextToSpeech:
    """TextToSpeech with a fake edge-tts and, unless given, no fallback (so no test ever touches the network)."""
    kwargs.setdefault("communicate_factory", factory())
    kwargs.setdefault("fallback", None)
    return TextToSpeech(**kwargs)


class FakeFallback:
    def __init__(self, audio: bytes = FALLBACK_MP3, error: Exception | None = None) -> None:
        self.audio, self.error = audio, error
        self.calls: list[tuple[str, str]] = []

    def __call__(self, text: str, language: str) -> bytes:
        self.calls.append((text, language))
        if self.error is not None:
            raise self.error
        return self.audio


def gemini_stt(llm: Any) -> SpeechToText:
    """STT_PROVIDER=gemini pipeline over a fake LLM (client or lazy provider)."""
    return SpeechToText(GeminiTranscriber(llm))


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
    assert tts().prepare(text, language)[1] == voice


def test_voice_for_defaults_to_english() -> None:
    assert voice_for("ar") == VOICES["ar"] == "ar-EG-SalmaNeural"
    assert voice_for("fr") == VOICES["en"] == "en-US-AriaNeural"


def test_tts_synthesizes_clean_text_with_the_arabic_voice() -> None:
    engine = tts()
    audio = engine.synthesize("## الجرعة\n- **قرصان** كل ٦ ساعات [S1]", "ar")
    assert audio == b"ID3\x04part1-part2"  # only audio chunks are kept, boundary events are ignored
    call = FakeCommunicate.instances[-1]
    assert call.voice == "ar-EG-SalmaNeural"
    assert call.text == "الجرعة. قرصان كل ٦ ساعات."
    assert call.kwargs["connect_timeout"] and call.kwargs["receive_timeout"]


def test_tts_uses_english_voice_for_english_answers() -> None:
    engine = tts()
    assert engine.synthesize("The most common side effect is **diarrhea** [S1].", "en")
    assert FakeCommunicate.instances[-1].voice == "en-US-AriaNeural"
    assert FakeCommunicate.instances[-1].text == "The most common side effect is diarrhea."


@pytest.mark.parametrize("error", [
    aiohttp.ClientConnectionError("network down"),
    edge_tts.exceptions.NoAudioReceived("no audio"),
    edge_tts.exceptions.WebSocketError("handshake failed"),
    OSError("DNS failure"),
])
def test_tts_network_errors_return_none(error: Exception) -> None:
    assert tts(communicate_factory=factory(error=error)).synthesize("Hello there.", "en") is None


def test_tts_factory_failure_returns_none() -> None:
    def broken(*_: Any, **__: Any) -> FakeCommunicate:
        raise ValueError("invalid voice")

    assert tts(communicate_factory=broken).synthesize("Hello there.", "en") is None


def test_tts_timeout_returns_none() -> None:
    assert tts(timeout_s=0.05, communicate_factory=factory(delay_s=0.5)).synthesize("Hello there.", "en") is None


def test_tts_no_audio_chunks_returns_none() -> None:
    assert tts(communicate_factory=factory(chunks=[])).synthesize("Hello.", "en") is None


def test_tts_skips_empty_text_without_calling_the_service() -> None:
    engine = tts()
    assert engine.synthesize("[S1] **  ** ---", "en") is None
    assert FakeCommunicate.instances == []


def test_tts_truncates_long_answers_at_a_sentence_boundary() -> None:
    tts(max_chars=120).synthesize(" ".join(f"Sentence number {i} is here [S1]." for i in range(40)), "en")
    spoken = FakeCommunicate.instances[-1].text
    assert len(spoken) <= 125 and spoken.endswith(".")


def test_tts_sync_wrapper_works_inside_a_running_event_loop() -> None:
    engine = tts()

    async def inside_loop() -> bytes | None:
        return engine.synthesize("Hello from a coroutine.", "en")

    assert asyncio.run(inside_loop()) == b"ID3\x04part1-part2"


def test_tts_async_api() -> None:
    engine = tts()
    assert asyncio.run(engine.asynthesize("Async hello.", "en")) == b"ID3\x04part1-part2"


# ----------------------------------------------------------------------------- speech-to-text

def test_stt_sends_audio_to_gemini_and_returns_english_transcript() -> None:
    llm = transcription_llm("  What are the main side effects   of Augmentin? ")
    t = gemini_stt(llm).transcribe(wav_bytes(), "question.wav", "audio/wav")
    assert t.text == "What are the main side effects of Augmentin?"
    assert t.language == "en" and t.mime_type == "audio/wav"

    call = llm.calls[-1]
    assert call["system"] == STT_PROMPT and "NEVER translate" in call["system"]
    assert call["schema"] is TRANSCRIPTION_SCHEMA
    audio_parts = [p for p in call["parts"] if isinstance(p, MediaPart)]
    assert len(audio_parts) == 1
    assert audio_parts[0].mime_type == "audio/wav"
    assert audio_parts[0].data == wav_bytes()


@pytest.mark.parametrize("transcript,language", [
    ("عندي صداع شديد ودوخة آخد دواء إيه؟", "ar"),       # Egyptian colloquial
    ("ما هي الآثار الجانبية للأوجمنتين؟", "ar"),          # MSA
    ("هل الـ Concor آمن مع البروفين؟", "ar"),             # Latin brand inside Arabic speech
    ("Is Concor safe with Brufen?", "en"),
])
def test_stt_detects_language_from_the_transcript(transcript: str, language: str) -> None:
    # the model's own language label is ignored in favour of the project's detector on the transcript
    t = gemini_stt(transcription_llm(transcript, language="en" if language == "ar" else "ar")).transcribe(wav_bytes())
    assert t.text == transcript and t.language == language


def test_stt_accepts_a_lazy_llm_provider() -> None:
    calls: list[int] = []
    llm = transcription_llm("Panadol dose?")

    def provider() -> FakeLLM:
        calls.append(1)
        return llm

    stt = gemini_stt(provider)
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
        gemini_stt(llm).transcribe(data, filename, content_type)
    assert llm.calls == []


def test_stt_rejects_oversized_audio() -> None:
    with pytest.raises(AudioError, match="too large"):
        gemini_stt(transcription_llm("x")).transcribe(b"RIFF" + b"\x00" * (11 * 1024 * 1024))


@pytest.mark.parametrize("reply", [
    {"transcript": "", "language": "en", "no_speech": True},
    {"transcript": "   ", "language": "en", "no_speech": False},
    {"transcript": "background noise", "language": "en", "no_speech": True},
])
def test_stt_no_speech_raises(reply: dict[str, Any]) -> None:
    with pytest.raises(AudioError, match="no speech"):
        gemini_stt(FakeLLM(reply)).transcribe(wav_bytes())


def test_stt_propagates_quota_errors() -> None:
    def exhausted(*_: Any) -> dict[str, Any]:
        raise LLMQuotaError("429 RESOURCE_EXHAUSTED per day")

    with pytest.raises(LLMQuotaError):
        gemini_stt(FakeLLM(exhausted)).transcribe(wav_bytes())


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


# ----------------------------------------------------------------------------- TTS fallback (edge-tts -> gTTS)

@pytest.mark.parametrize("edge", [
    factory(error=edge_tts.exceptions.WebSocketError("403 Invalid response status")),
    factory(error=aiohttp.ClientConnectionError("network down")),
    factory(chunks=[]),                                                     # NoAudio: stream ended without audio
    factory(chunks=[{"type": "audio", "data": b"<html>blocked</html>"}]),  # not an MP3
    factory(delay_s=0.5),                                                   # stalled websocket
])
def test_tts_falls_back_to_gtts_when_edge_tts_fails(edge: Any) -> None:
    fallback = FakeFallback()
    speech = tts(communicate_factory=edge, fallback=fallback, timeout_s=0.1).synthesize_audio(
        "## الجرعة\n- **قرصان** كل ٦ ساعات [S1]", "ar")
    assert speech is not None and speech.engine == "gtts" and speech.data == FALLBACK_MP3
    assert fallback.calls == [("الجرعة. قرصان كل ٦ ساعات.", "ar")]  # same clean text, Arabic language code


def test_tts_prefers_edge_tts_and_reports_the_engine() -> None:
    fallback = FakeFallback()
    speech = tts(fallback=fallback).synthesize_audio("The most common side effect is **diarrhea** [S1].", "en")
    assert speech is not None and speech.engine == "edge-tts" and speech.voice == "en-US-AriaNeural"
    assert speech.text == "The most common side effect is diarrhea." and fallback.calls == []


def test_tts_fallback_detects_the_language_when_not_given() -> None:
    fallback = FakeFallback()
    tts(communicate_factory=factory(chunks=[]), fallback=fallback).synthesize("ما هي جرعة البنادول؟")
    assert fallback.calls[-1][1] == "ar"


@pytest.mark.parametrize("fallback", [FakeFallback(error=OSError("Failed to connect")), FakeFallback(audio=b""),
                                      FakeFallback(audio=b"not an mp3")])
def test_tts_returns_none_when_every_engine_fails(fallback: FakeFallback) -> None:
    assert tts(communicate_factory=factory(chunks=[]), fallback=fallback).synthesize("Hello there.", "en") is None
    assert len(fallback.calls) == 1


def test_tts_hard_deadline_abandons_a_blocked_edge_worker() -> None:
    """A stream that blocks its event loop cannot be cancelled by asyncio.timeout: the thread deadline must win."""
    class Blocking:
        def __init__(self, *_: Any, **__: Any) -> None: ...

        async def stream(self) -> AsyncIterator[dict[str, Any]]:
            time.sleep(1.5)  # synchronous stall (e.g. a hung DNS lookup)
            yield {"type": "audio", "data": b"ID3late"}

    fallback = FakeFallback()
    t0 = time.perf_counter()
    speech = tts(communicate_factory=Blocking, fallback=fallback, timeout_s=0.05, grace_s=0.2).synthesize_audio(
        "Hello there.", "en")
    assert speech is not None and speech.engine == "gtts"
    assert time.perf_counter() - t0 < 1.2


def test_gtts_synthesize_uses_the_right_language(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, Any]] = []

    class FakeGTTS:
        def __init__(self, text: str, **kwargs: Any) -> None:
            seen.append({"text": text, **kwargs})

        def write_to_fp(self, fp: io.BytesIO) -> None:
            fp.write(b"ID3\x04gtts")

    monkeypatch.setattr(audio_handler, "gTTS", FakeGTTS)
    assert gtts_synthesize("مرحبا", "ar") == b"ID3\x04gtts"
    assert gtts_synthesize("Hello", "fr") == b"ID3\x04gtts"
    assert [s["lang"] for s in seen] == ["ar", "en"]
    assert all(s["lang_check"] is False and s["timeout"] for s in seen)


@pytest.mark.parametrize("data,ok", [(b"ID3\x04abc", True), (b"\xff\xf3\x84\x00", True), (b"", False),
                                     (b"RIFF....WAVE", False), (None, False)])
def test_is_mp3(data: bytes | None, ok: bool) -> None:
    assert is_mp3(data) is ok


# ----------------------------------------------------------------------------- recording validation

def test_inspect_wav_reports_duration_and_level() -> None:
    stats = inspect_wav(wav_bytes(seconds=1.5, amplitude=0.5))
    assert stats is not None and stats.sample_rate == 16000 and stats.channels == 1
    assert stats.duration_s == pytest.approx(1.5, abs=0.01)
    assert stats.peak == pytest.approx(0.5, abs=0.01) and stats.rms == pytest.approx(0.5 / math.sqrt(2), abs=0.01)


def test_inspect_wav_handles_8_bit_stereo_and_garbage() -> None:
    stats = inspect_wav(wav_bytes(seconds=1.0, rate=8000, amplitude=0.4, channels=2, width=1))
    assert stats is not None and stats.channels == 2 and stats.duration_s == pytest.approx(1.0, abs=0.01)
    assert stats.peak == pytest.approx(0.4, abs=0.02)
    assert inspect_wav(b"RIFF\x00\x00\x00\x00WAVEjunk") is None


@pytest.mark.parametrize("data,mime,reason", [
    (wav_bytes(seconds=0.3), "audio/wav", "too short"),
    (wav_bytes(seconds=2.0, amplitude=0.0), "audio/wav", "no sound"),
    (wav_bytes(seconds=2.0, amplitude=0.004), "audio/wav", "no sound"),
    (b"\x1a\x45\xdf\xa3" + b"\x00" * 300, "audio/webm", "too short"),
    (b"OggS" + b"\x00" * 500, "audio/ogg", "too short"),
])
def test_validate_audio_rejects_short_or_silent_recordings(data: bytes, mime: str, reason: str) -> None:
    with pytest.raises(AudioError, match=reason) as exc:
        validate_audio(data, mime)
    assert any("؀" <= ch <= "ۿ" for ch in exc.value.message_ar)  # bilingual: a real Arabic message


@pytest.mark.parametrize("data,mime", [
    (wav_bytes(seconds=0.8), "audio/wav"),
    (wav_bytes(seconds=1.0, amplitude=0.05), "audio/wav"),  # quiet but audible speech
    (b"\x1a\x45\xdf\xa3" + b"\x00" * 4000, "audio/webm"),
    (b"ID3\x04" + b"\x00" * 4000, "audio/mp3"),
    (b"RIFF\x00\x00\x00\x00WAVEjunk", "audio/wav"),  # unreadable WAV variant: left to the model
])
def test_validate_audio_accepts_usable_recordings(data: bytes, mime: str) -> None:
    validate_audio(data, mime)


@pytest.mark.parametrize("data", [wav_bytes(seconds=0.2), wav_bytes(seconds=3.0, amplitude=0.0)])
def test_stt_rejects_short_or_silent_wav_without_calling_gemini(data: bytes) -> None:
    llm = transcription_llm("Thank you.")  # what a model might hallucinate on silence
    with pytest.raises(AudioError):
        gemini_stt(llm).transcribe(data, "question.wav", "audio/wav")
    assert llm.calls == []


# ----------------------------------------------------------------------------- transcript-only STT output

def test_stt_prompt_demands_a_clean_transcript_only() -> None:
    for rule in ("ONLY the words", "NEVER translate", "Egyptian", "Modern Standard Arabic", "no_speech=true",
                 "timestamps", "markdown", "Never guess"):
        assert rule in STT_PROMPT


@pytest.mark.parametrize("raw,clean", [
    ("Transcript: What is the dose of Panadol?", "What is the dose of Panadol?"),
    ('"What are the side effects of Augmentin?"', "What are the side effects of Augmentin?"),
    ("**ينفع آخد بروفين مع كونكور؟**", "ينفع آخد بروفين مع كونكور؟"),
    ("[00:01] عندي صداع شديد ودوخة [noise] آخد دواء إيه ؟", "عندي صداع شديد ودوخة آخد دواء إيه؟"),
    ("00:00:01.200 --> 00:00:03.000 Is Concor safe?", "Is Concor safe?"),
    ("Speaker 1: «هل كتافلام آمن أثناء الحمل؟»", "هل كتافلام آمن أثناء الحمل؟"),
    ("```\nCan I take Panadol at 10:30 (00:12)?\n```", "Can I take Panadol at 10:30?"),
    ("Is snake_case_word kept?", "Is snake_case_word kept?"),
])
def test_clean_transcript(raw: str, clean: str) -> None:
    assert clean_transcript(raw) == clean


def test_stt_cleans_model_extras_from_the_transcript() -> None:
    t = gemini_stt(transcription_llm('Transcript: "**What is the dose of Panadol?**"')).transcribe(wav_bytes())
    assert t.text == "What is the dose of Panadol?"


def test_stt_no_speech_error_is_bilingual() -> None:
    with pytest.raises(AudioError, match="no speech") as exc:
        gemini_stt(transcription_llm("[silence]")).transcribe(wav_bytes())
    assert "لم يتم التعرّف" in exc.value.message_ar


# ----------------------------------------------------------------------------- live speech synthesis (network)

@pytest.mark.live
@pytest.mark.parametrize("text,language,voice", [
    ("هل كتافلام آمن أثناء الحمل؟", "ar", "ar-EG-SalmaNeural"),
    ("What are the main side effects of Augmentin?", "en", "en-US-AriaNeural"),
])
def test_live_tts_returns_playable_mp3(text: str, language: str, voice: str) -> None:
    speech = TextToSpeech().synthesize_audio(text, language)
    assert speech is not None and is_mp3(speech.data) and len(speech.data) > 5000
    assert speech.voice == voice or speech.engine == "gtts"


@pytest.mark.live
@pytest.mark.parametrize("text,language", [("هل كتافلام آمن أثناء الحمل؟", "ar"), ("Is Panadol safe?", "en")])
def test_live_gtts_fallback_returns_playable_mp3(text: str, language: str) -> None:
    audio = gtts_synthesize(text, language)
    assert is_mp3(audio) and len(audio) > 5000

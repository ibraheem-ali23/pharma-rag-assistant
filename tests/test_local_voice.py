"""Local voice pipeline: faster-whisper STT (fake model offline, real model in `live` tests), offline Windows
SAPI speech and the edge-tts -> gTTS -> offline fallback chain."""
from __future__ import annotations

import io
import sys
import threading
import time
import wave
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.config import get_settings
from src.voice.audio_handler import AudioError, SpeechToText, TextToSpeech, is_wav
from src.voice.sapi_tts import SapiSynthesizer, default_offline_synth, lcid_language, pcm_to_wav
from src.voice.whisper_stt import (
    AudioDecodeError, RawTranscript, WhisperTranscriber, best_supported_language, decode_audio_bytes,
)
from test_voice import FakeFallback, factory, wav_bytes

WAV_STUB = pcm_to_wav(b"\x00\x01" * 2205)  # 0.1 s of 22 kHz PCM


# ----------------------------------------------------------------------------- faster-whisper (fake model)

class FakeWhisperModel:
    """Mimics faster_whisper.WhisperModel.transcribe: returns (segments generator, info)."""

    def __init__(self, script: list[tuple[str, str, list[tuple[str, float]]]]) -> None:
        self.script = script  # (text, detected language, all_language_probs) per call
        self.calls: list[dict[str, Any]] = []

    def transcribe(self, audio: np.ndarray, **kwargs: Any) -> tuple[Any, Any]:
        self.calls.append({"samples": audio.size, **kwargs})
        text, lang, probs = self.script.pop(0)
        forced = kwargs.get("language")
        info = SimpleNamespace(language=forced or lang, language_probability=0.9, all_language_probs=None if forced
                               else probs, duration=audio.size / 16000)
        segments = (SimpleNamespace(text=t) for t in ([text] if text else []))
        return segments, info


def whisper(script: list[tuple[str, str, list[tuple[str, float]]]], **kwargs: Any) -> tuple[WhisperTranscriber,
                                                                                               FakeWhisperModel]:
    model = FakeWhisperModel(script)
    created: list[tuple[str, dict[str, Any]]] = []

    def make(size: str, **kw: Any) -> FakeWhisperModel:
        created.append((size, kw))
        return model

    t = WhisperTranscriber(model_factory=make, **kwargs)
    t.created = created  # type: ignore[attr-defined]
    return t, model


def test_whisper_transcribes_english_with_vad_and_int8_cpu() -> None:
    t, model = whisper([(" What is the dose of Panadol? ", "en", [("en", 0.97), ("ar", 0.01)])], beam_size=1)
    raw = t.transcribe_audio(wav_bytes(seconds=1.5), "audio/wav")
    assert raw.text == "What is the dose of Panadol?" and raw.language == "en" and not raw.no_speech
    call = model.calls[0]
    assert call["language"] is None and call["vad_filter"] is True and call["beam_size"] == 1
    assert call["condition_on_previous_text"] is False and call["samples"] == 24000      # decoded to 16 kHz mono
    assert t.created == [("tiny", {"device": "cpu", "compute_type": "int8", "cpu_threads": 0,  # type: ignore[attr-defined]
                                    "download_root": str(t.download_root)})]


def test_whisper_redecodes_unsupported_language_as_arabic() -> None:
    # Egyptian Arabic is sometimes detected as Persian / Urdu: decode again as the likelier supported language
    t, model = whisper([("خطا", "fa", [("fa", 0.5), ("ar", 0.4), ("ur", 0.05), ("en", 0.01)]),
                        ("ينفع آخد بروفين مع كونكور؟", "ar", [])])
    raw = t.transcribe_audio(wav_bytes(), "audio/wav")
    assert raw.text == "ينفع آخد بروفين مع كونكور؟" and raw.language == "ar"
    assert [c["language"] for c in model.calls] == [None, "ar"]


@pytest.mark.parametrize("probs,detected,expected", [
    ([("en", 0.9)], "en", "en"), ([("ar", 0.8)], "ar", "ar"),
    ([("fa", 0.6), ("ar", 0.3), ("en", 0.1)], "fa", "ar"), ([("de", 0.6), ("en", 0.3)], "de", "en"),
    (None, "ja", "ar"),
])
def test_best_supported_language(probs: list[tuple[str, float]] | None, detected: str, expected: str) -> None:
    assert best_supported_language(probs, detected) == expected


def test_whisper_loads_the_model_once_even_under_concurrency() -> None:
    t, _ = whisper([])
    threads = [threading.Thread(target=t.load) for _ in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert len(t.created) == 1 and t.loaded and t.load() == 0.0  # type: ignore[attr-defined]


def test_whisper_silence_is_no_speech() -> None:
    t, _ = whisper([("", "en", [("en", 0.5)])])
    assert t.transcribe_audio(wav_bytes(), "audio/wav").no_speech


def test_whisper_label() -> None:
    assert WhisperTranscriber("base", compute_type="int8").label == "faster-whisper base (int8)"


def test_decode_audio_bytes_resamples_real_wav_with_pyav() -> None:
    audio = decode_audio_bytes(wav_bytes(seconds=2.0, rate=44100, channels=2))
    assert audio.dtype == np.float32 and abs(audio.size - 32000) <= 160 and 0.1 < float(np.abs(audio).max()) <= 1.0


def test_decode_audio_bytes_rejects_garbage() -> None:
    with pytest.raises(AudioDecodeError):
        decode_audio_bytes(b"\x1a\x45\xdf\xa3" + b"\x00" * 4000)  # webm magic, no real stream


def test_speech_to_text_with_whisper_cleans_and_detects_language() -> None:
    t, _ = whisper([("Transcript: هل كتافلام آمن أثناء الحمل ؟", "ar", [("ar", 0.95)])])
    result = SpeechToText(t).transcribe(wav_bytes(), "question.wav", "audio/wav")
    assert result.text == "هل كتافلام آمن أثناء الحمل؟" and result.language == "ar"


def test_speech_to_text_turns_undecodable_audio_into_a_bilingual_error() -> None:
    t, _ = whisper([])
    with pytest.raises(AudioError, match="could not be decoded") as exc:
        SpeechToText(t).transcribe(b"OggS" + b"\x00" * 4000, "q.ogg", "audio/ogg")
    assert "تعذّرت قراءة" in exc.value.message_ar


def test_speech_to_text_rejects_silent_wav_before_whisper_runs() -> None:
    t, model = whisper([])
    with pytest.raises(AudioError, match="no sound"):
        SpeechToText(t).transcribe(wav_bytes(seconds=2.0, amplitude=0.0), "q.wav", "audio/wav")
    assert model.calls == [] and not t.loaded


# ----------------------------------------------------------------------------- offline TTS fallback chain

class FakeOffline:
    def __init__(self, audio: bytes = WAV_STUB, error: Exception | None = None) -> None:
        self.audio, self.error = audio, error
        self.calls: list[tuple[str, str]] = []

    def __call__(self, text: str, language: str) -> bytes:
        self.calls.append((text, language))
        if self.error is not None:
            raise self.error
        return self.audio


def failing_edge() -> Any:
    return factory(error=OSError("Cannot connect to host speech.platform.bing.com"))


def test_offline_voice_speaks_when_every_online_engine_fails() -> None:
    offline = FakeOffline()
    t = TextToSpeech(communicate_factory=failing_edge(), fallback=FakeFallback(error=OSError("no internet")),
                     offline=offline)
    speech = t.synthesize_audio("الجرعة **500 mg** [S1].", "ar")
    assert speech is not None and speech.engine == "windows-sapi" and speech.mime_type == "audio/wav"
    assert speech.data == WAV_STUB and offline.calls == [("الجرعة 500 mg.", "ar")]


def test_online_engines_are_skipped_during_the_offline_cooldown() -> None:
    gtts = FakeFallback(error=OSError("no internet"))
    offline = FakeOffline()
    t = TextToSpeech(communicate_factory=failing_edge(), fallback=gtts, offline=offline, offline_cooldown_s=60)
    t.synthesize_audio("First answer.", "en")
    t.synthesize_audio("Second answer.", "en")
    assert len(gtts.calls) == 1 and len(offline.calls) == 2          # second request went straight offline

    t._online_retry_at = time.monotonic() - 1                          # cooldown over: online engines retried
    t.synthesize_audio("Third answer.", "en")
    assert len(gtts.calls) == 2


def test_online_voice_still_wins_when_available() -> None:
    offline = FakeOffline()
    speech = TextToSpeech(communicate_factory=factory(), fallback=None, offline=offline).synthesize_audio("Hi.", "en")
    assert speech is not None and speech.engine == "edge-tts" and speech.mime_type == "audio/mpeg"
    assert offline.calls == []


@pytest.mark.parametrize("offline", [FakeOffline(error=RuntimeError("no Arabic voice")), FakeOffline(audio=b"ID3x")])
def test_broken_offline_voice_returns_no_audio(offline: FakeOffline) -> None:
    t = TextToSpeech(communicate_factory=failing_edge(), fallback=None, offline=offline)
    assert t.synthesize_audio("Answer.", "en") is None


def test_pcm_to_wav_and_lcid_parsing() -> None:
    with wave.open(io.BytesIO(WAV_STUB)) as w:
        assert (w.getframerate(), w.getsampwidth(), w.getnchannels(), w.getnframes()) == (22050, 2, 1, 2205)
    assert is_wav(WAV_STUB)
    assert lcid_language("0c01") == 0x01 and lcid_language("401") == 0x01   # Arabic (Egypt / Saudi Arabia)
    assert lcid_language("409;9") == 0x09 and lcid_language("") is None and lcid_language("zz") is None


# ----------------------------------------------------------------------------- real Windows SAPI (offline, local)

@pytest.mark.skipif(sys.platform != "win32", reason="Windows SAPI only")
def test_real_sapi_voice_speaks_english_offline() -> None:
    synth = default_offline_synth()
    assert isinstance(synth, SapiSynthesizer)
    wav = synth("The usual adult dose is one tablet every six hours.", "en")
    assert is_wav(wav)
    with wave.open(io.BytesIO(wav)) as w:
        assert w.getnframes() / w.getframerate() > 1.5


@pytest.mark.skipif(sys.platform != "win32", reason="Windows SAPI only")
def test_real_sapi_voice_speaks_arabic_when_an_arabic_voice_is_installed() -> None:
    synth = SapiSynthesizer()
    if "ar" not in synth.voice_names():
        pytest.skip("no Arabic Windows voice installed (Settings > Time & language > Speech)")
    wav = synth("الجرعة المعتادة للبالغين قرص واحد كل ست ساعات.", "ar")
    with wave.open(io.BytesIO(wav)) as w:
        assert w.getnframes() / w.getframerate() > 1.5


# ----------------------------------------------------------------------------- live: real faster-whisper model

@pytest.mark.live
@pytest.mark.skipif(sys.platform != "win32", reason="uses the Windows voice to produce test speech")
@pytest.mark.parametrize("text,language,keyword", [
    ("What are the side effects of Augmentin?", "en", "side effects"),
    ("ما هي الآثار الجانبية للأوجمنتين؟", "ar", "الجانبية"),
])
def test_live_whisper_transcribes_real_speech(text: str, language: str, keyword: str) -> None:
    synth = SapiSynthesizer()
    if language not in synth.voice_names():
        pytest.skip(f"no Windows voice for {language}")
    s = get_settings()
    stt = WhisperTranscriber(s.whisper_model, compute_type=s.whisper_compute_type, beam_size=s.whisper_beam_size)
    raw: RawTranscript = stt.transcribe_audio(synth(text, language), "audio/wav")
    assert raw.language == language and keyword in raw.text

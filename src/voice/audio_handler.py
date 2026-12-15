"""Bilingual voice pipeline: speech-to-text (local faster-whisper by default) and text-to-speech (edge-tts, with
gTTS and an offline Windows SAPI voice as fallbacks).

STT  audio bytes (WAV / MP3 / WEBM / OGG / FLAC) -> validation (size, format, and for WAV: duration and silence)
     -> a `Transcriber`: local faster-whisper (STT_PROVIDER=local, default) or Gemini audio input
        (STT_PROVIDER=gemini) in the spoken language (Egyptian Arabic, MSA or English, never translated)
     -> defensive cleanup of labels / markdown / timestamps -> transcript + detected language.
TTS  answer text -> markdown/citation cleanup -> edge-tts (ar-EG-SalmaNeural / en-US-AriaNeural) -> MP3 bytes.
     edge-tts is a websocket service that occasionally stalls, so every attempt runs under a hard deadline and
     any failure (timeout, network, invalid output) falls back to Google TTS (gTTS), then to the offline Windows
     voice (SAPI, WAV), so speech still works with no internet at all. After the online engines fail, they are
     skipped for a short cooldown so an offline machine answers instantly. If every engine fails, None is
     returned so a chat reply is never lost because speech failed.

Verified against edge-tts 7.4.2: `Communicate(text, voice, *, rate=..., connect_timeout=..., receive_timeout=...)`,
`Communicate.stream()` yields `{"type": "audio", "data": bytes}` chunks; gTTS 2.5.4:
`gTTS(text, lang=..., lang_check=..., timeout=...).write_to_fp(fp)`.
"""
from __future__ import annotations

import asyncio
import io
import logging
import re
import time
import wave
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import edge_tts
import numpy as np
from gtts import gTTS

from src.rag.llm import LLMClient, media_part
from src.rag.query_analyzer import Language, detect_language
from src.text_utils import truncate_at_sentence
from src.voice.whisper_stt import AudioDecodeError, RawTranscript

log = logging.getLogger(__name__)

MAX_AUDIO_BYTES = 10 * 1024 * 1024
MIN_SPEECH_SECONDS = 0.6          # shorter WAV recordings are accidental taps, not questions
MIN_COMPRESSED_BYTES = 1200       # WEBM/OGG/MP3 below this cannot hold half a second of speech
SILENCE_PEAK = 0.01               # full-scale fraction: below this the microphone captured nothing (muted)
SILENCE_RMS = 0.002

VOICES: dict[str, str] = {"ar": "ar-EG-SalmaNeural", "en": "en-US-AriaNeural"}
AUDIO_MIME_BY_EXT: dict[str, str] = {
    ".wav": "audio/wav", ".mp3": "audio/mp3", ".webm": "audio/webm", ".ogg": "audio/ogg", ".oga": "audio/ogg",
    ".opus": "audio/ogg", ".flac": "audio/flac",
}
SUPPORTED_AUDIO_MIME: frozenset[str] = frozenset(AUDIO_MIME_BY_EXT.values())
_MIME_ALIASES: dict[str, str] = {
    "audio/x-wav": "audio/wav", "audio/wave": "audio/wav", "audio/vnd.wave": "audio/wav", "audio/mpeg": "audio/mp3",
    "audio/mpeg3": "audio/mp3", "audio/x-mpeg-3": "audio/mp3", "video/webm": "audio/webm", "audio/x-flac": "audio/flac",
    "application/ogg": "audio/ogg",
}

TRANSCRIPTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "transcript": {"type": "string", "description": "only the spoken words, in the spoken language and script"},
        "language": {"type": "string", "enum": ["ar", "en"]},
        "no_speech": {"type": "boolean", "description": "true if the audio contains no intelligible speech"},
    },
    "required": ["transcript", "language", "no_speech"],
}

STT_PROMPT = """You are the speech-to-text engine of a bilingual (Arabic/English) drug-information assistant.
Output ONLY the words the speaker said, as one clean line of plain text.

Language and script:
- Egyptian colloquial Arabic or Modern Standard Arabic: write it in Arabic script exactly as spoken.
  Keep the dialect (do not convert colloquial Egyptian into MSA).
- English: write it in English.
- NEVER translate, summarize, correct, complete or answer the question.
- Drug and brand names stay as spoken: an Arabic speaker saying "بروفين" stays in Arabic script; an English brand
  pronounced inside an Arabic sentence may stay in Latin script (e.g. "هل الـ Concor آمن؟").

Formatting:
- Normal punctuation; end a question with "?" in English or "؟" in Arabic.
- No commentary, explanations, labels such as "Transcript:" or "Speaker:", quotation marks, markdown,
  timestamps, or sound annotations such as [music] or (noise).

Silence:
- If there is no intelligible speech (silence, background noise, music, breathing), return an empty transcript
  and no_speech=true. Never guess or invent words."""


class AudioError(ValueError):
    """The audio cannot be transcribed (empty, too short, silent, too large, unsupported, or no speech)."""

    def __init__(self, message: str, message_ar: str | None = None) -> None:
        super().__init__(message)
        self.message_ar: str = message_ar or message


@dataclass(frozen=True)
class Transcription:
    text: str
    language: Language
    mime_type: str


@dataclass(frozen=True)
class WavStats:
    duration_s: float
    sample_rate: int
    channels: int
    peak: float  # 0..1 of full scale
    rms: float   # 0..1 of full scale


# ----------------------------------------------------------------------------- format detection & validation

def sniff_audio_mime(data: bytes) -> str | None:
    """Detect the audio container from its magic bytes (browsers often send a generic content type)."""
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "audio/wav"
    if data[:3] == b"ID3" or (len(data) > 1 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0):
        return "audio/mp3"
    if data[:4] == b"OggS":
        return "audio/ogg"
    if data[:4] == b"\x1a\x45\xdf\xa3":
        return "audio/webm"
    if data[:4] == b"fLaC":
        return "audio/flac"
    return None


def resolve_audio_mime(data: bytes, filename: str = "", content_type: str | None = None) -> str:
    """Magic bytes first, then the file extension, then the declared content type."""
    declared = (content_type or "").split(";")[0].strip().lower()
    declared = _MIME_ALIASES.get(declared, declared)
    for candidate in (sniff_audio_mime(data), AUDIO_MIME_BY_EXT.get(Path(filename).suffix.lower()), declared):
        if candidate in SUPPORTED_AUDIO_MIME:
            return candidate
    raise AudioError("unsupported audio format (use WAV, MP3, WEBM, OGG or FLAC)",
                     "صيغة الصوت غير مدعومة (استخدم WAV أو MP3 أو WEBM أو OGG أو FLAC)")


def inspect_wav(data: bytes) -> WavStats | None:
    """Duration and loudness of an integer-PCM WAV; None if the file is a WAV variant `wave` cannot read."""
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            channels, width, rate, frames = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            raw = w.readframes(frames)
    except (wave.Error, EOFError, ValueError):
        return None
    if rate <= 0 or channels <= 0 or width not in (1, 2, 4):
        return None
    usable = len(raw) - len(raw) % (width * channels)
    if width == 1:  # 8-bit WAV is unsigned
        samples = (np.frombuffer(raw[:usable], dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        dtype = np.int16 if width == 2 else np.int32
        samples = np.frombuffer(raw[:usable], dtype=dtype).astype(np.float32) / float(2 ** (8 * width - 1))
    n_frames = samples.size // channels
    if n_frames == 0:
        return WavStats(0.0, rate, channels, 0.0, 0.0)
    return WavStats(
        duration_s=n_frames / rate,
        sample_rate=rate,
        channels=channels,
        peak=float(np.max(np.abs(samples))),
        rms=float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)))),
    )


def validate_audio(data: bytes, mime: str) -> None:
    """Reject recordings that cannot contain a question before any Gemini quota is spent on them."""
    if mime == "audio/wav":
        stats = inspect_wav(data)
        if stats is None:
            return  # e.g. float WAV: let the model decide
        if stats.duration_s < MIN_SPEECH_SECONDS:
            raise AudioError(
                f"the recording is too short ({stats.duration_s:.1f}s) — hold the mic and speak for at least a second",
                "التسجيل قصير جدًا — اضغط على الميكروفون وتحدّث لمدة ثانية على الأقل")
        if stats.peak < SILENCE_PEAK or stats.rms < SILENCE_RMS:
            raise AudioError("no sound was captured — check that your microphone is not muted",
                             "لم يُلتقط أي صوت — تأكّد من أن الميكروفون غير مكتوم")
    elif len(data) < MIN_COMPRESSED_BYTES:
        raise AudioError("the recording is too short — hold the mic and speak for at least a second",
                         "التسجيل قصير جدًا — اضغط على الميكروفون وتحدّث لمدة ثانية على الأقل")


# ----------------------------------------------------------------------------- speech-to-text

_FENCE_RE = re.compile(r"```[a-zA-Z]*|```")
_LABEL_RE = re.compile(r"^\s*(?:transcript(?:ion)?|speaker\s*\d*|user|النص|المتحدث)\s*[:：]\s*", re.I)
_TS = r"\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d+)?"
# a leading "00:01 -" / "00:01 --> 00:04" cue, or a "(00:12)" mark anywhere; a spoken time ("at 10:30") stays
_TIMESTAMP_RE = re.compile(rf"^\s*[\[(]?{_TS}[\])]?(?:\s*-->?\s*{_TS})?\s*[-–:]?\s*|\({_TS}\)", re.M)
_ANNOTATION_RE = re.compile(r"\[[^\]]*\]")
_MARKDOWN_RE = re.compile(r"[*#`>]+|(?<!\w)_+|_+(?!\w)")
_QUOTES = "\"'“”«»‘’`"


def clean_transcript(text: str) -> str:
    """Strip anything that is not speech (labels, timestamps, [noise] tags, markdown, wrapping quotes)."""
    text = _FENCE_RE.sub(" ", text)
    text = _TIMESTAMP_RE.sub(" ", text)
    text = _ANNOTATION_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = _LABEL_RE.sub("", text)
    text = _MARKDOWN_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    while len(text) >= 2 and text[0] in _QUOTES and text[-1] in _QUOTES:
        text = text[1:-1].strip()
    return re.sub(r"\s+([?؟.,!،])", r"\1", text)


class Transcriber(Protocol):
    """A speech recogniser: audio bytes -> what was heard (raises on service errors)."""

    name: str

    def transcribe_audio(self, data: bytes, mime: str) -> RawTranscript: ...


class GeminiTranscriber:
    """Cloud STT (STT_PROVIDER=gemini): Gemini multimodal audio input with a strict transcript-only prompt.

    `llm` may be a client or a zero-argument provider, so the client (and its API key) is only needed when audio
    is actually transcribed. Quota/LLM errors propagate as `LLMQuotaError` / `LLMError`.
    """

    name = "gemini"

    def __init__(self, llm: LLMClient | Callable[[], LLMClient]) -> None:
        self._llm = llm

    @property
    def llm(self) -> LLMClient:
        return self._llm if hasattr(self._llm, "generate_json") else self._llm()  # type: ignore[operator,return-value]

    def transcribe_audio(self, data: bytes, mime: str) -> RawTranscript:
        out = self.llm.generate_json(
            STT_PROMPT, [media_part(data, mime), "Transcribe the spoken question in this audio."], TRANSCRIPTION_SCHEMA
        )
        lang = str(out.get("language", "")) or None
        return RawTranscript(str(out.get("transcript", "")), lang, bool(out.get("no_speech")))


class SpeechToText:
    """Validates a recording, runs the configured `Transcriber` and cleans the transcript."""

    def __init__(self, transcriber: Transcriber) -> None:
        self.transcriber = transcriber

    def transcribe(self, data: bytes, filename: str = "", content_type: str | None = None) -> Transcription:
        if not data:
            raise AudioError("the recording is empty", "التسجيل الصوتي فارغ")
        if len(data) > MAX_AUDIO_BYTES:
            raise AudioError(f"audio too large ({len(data) / 1e6:.1f} MB > {MAX_AUDIO_BYTES / 1e6:.0f} MB)",
                             f"الملف الصوتي كبير جدًا (الحد الأقصى {MAX_AUDIO_BYTES // 1_000_000} ميجابايت)")
        mime = resolve_audio_mime(data, filename, content_type)
        validate_audio(data, mime)
        try:
            raw = self.transcriber.transcribe_audio(data, mime)
        except AudioDecodeError as exc:
            log.warning("undecodable audio (%s): %s", mime, exc)
            raise AudioError("the recording could not be decoded — please record again",
                             "تعذّرت قراءة التسجيل الصوتي — يُرجى التسجيل مرة أخرى") from exc
        text = clean_transcript(raw.text)
        if not text or raw.no_speech or not re.search(r"\w", text):
            raise AudioError("no speech was detected in the recording — please speak clearly and try again",
                             "لم يتم التعرّف على أي كلام في التسجيل — يُرجى التحدث بوضوح والمحاولة مرة أخرى")
        return Transcription(text=text, language=detect_language(text), mime_type=mime)


# ----------------------------------------------------------------------------- text cleanup for speech

_CITATION_RE = re.compile(r"\s*\[\s*S\d+(?:\s*[,،;]\s*S?\d+)*\s*\]")
_CODE_FENCE_RE = re.compile(r"```.*?```", re.S)
_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s*", re.M)
_QUOTE_RE = re.compile(r"^\s*>+\s?", re.M)
_RULE_RE = re.compile(r"^\s*(?:[-*_]\s*){3,}$", re.M)
_BULLET_RE = re.compile(r"^\s*(?:[-*+•▪●◦–]|\d+[.)]|[٠-٩]+[.)])\s+", re.M)
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*$", re.M)
_BOLD_RE = re.compile(r"(\*\*|__)(.+?)\1", re.S)
_ITALIC_RE = re.compile(r"(?<![\w*])([*_])(?!\s)(.+?)(?<!\s)\1(?![\w*])")
_INLINE_CODE_RE = re.compile(r"`([^`]*)`")
_STRAY_MARKS_RE = re.compile(r"[*#`~|>]+|(?<!\w)_+|_+(?!\w)")
_END_PUNCT = ".!?؟:;،,…"


def clean_for_speech(text: str) -> str:
    """Turn a markdown answer with [S#] citations into plain sentences that read naturally aloud."""
    text = _CODE_FENCE_RE.sub(" ", text)
    text = _IMAGE_RE.sub("", text)
    text = _LINK_RE.sub(r"\1", text)
    text = _URL_RE.sub("", text)
    text = _HTML_TAG_RE.sub("", text)
    text = _CITATION_RE.sub("", text)
    text = _TABLE_SEP_RE.sub("", text)
    text = _RULE_RE.sub("", text)
    text = _HEADING_RE.sub("", text)
    text = _QUOTE_RE.sub("", text)
    text = _BULLET_RE.sub("", text)
    text = _INLINE_CODE_RE.sub(r"\1", text)
    text = _BOLD_RE.sub(r"\2", text)
    text = _ITALIC_RE.sub(r"\2", text)
    text = text.replace("|", ", ")
    text = _STRAY_MARKS_RE.sub("", text)

    sentences: list[str] = []
    for line in text.splitlines():
        line = re.sub(r"\s+", " ", line).strip(" ,،")
        if not line:
            continue
        # headings and list items become separate sentences so the voice pauses between them
        sentences.append(line if line[-1] in _END_PUNCT else line + ".")
    spoken = " ".join(sentences)
    spoken = re.sub(r"\s+([.,!?؟:;،])", r"\1", spoken)
    return re.sub(r"([.!?؟])\.", r"\1", spoken).strip()


def voice_for(language: str) -> str:
    return VOICES["ar" if language == "ar" else "en"]


def is_mp3(data: bytes | None) -> bool:
    return bool(data) and sniff_audio_mime(data) == "audio/mp3"  # type: ignore[arg-type]


# ----------------------------------------------------------------------------- text-to-speech

TTSEngine = Literal["edge-tts", "gtts", "windows-sapi"]


class _Communicator(Protocol):
    def stream(self) -> AsyncIterator[dict[str, Any]]: ...


CommunicateFactory = Callable[..., _Communicator]
FallbackSynth = Callable[[str, str], bytes]  # (speech text, "ar" | "en") -> MP3 bytes; raises on failure
OfflineSynth = Callable[[str, str], bytes]   # (speech text, "ar" | "en") -> WAV bytes; raises on failure


def gtts_synthesize(text: str, language: str, timeout_s: float = 15.0) -> bytes:
    """Google Translate TTS (gTTS): plainer voice than edge-tts, but a simple HTTPS API that rarely stalls."""
    buf = io.BytesIO()
    gTTS(text, lang="ar" if language == "ar" else "en", lang_check=False, timeout=timeout_s).write_to_fp(buf)
    return buf.getvalue()


def is_wav(data: bytes | None) -> bool:
    return bool(data) and sniff_audio_mime(data) == "audio/wav"  # type: ignore[arg-type]


@dataclass(frozen=True)
class SpeechAudio:
    data: bytes
    engine: TTSEngine
    voice: str
    text: str
    mime_type: str = "audio/mpeg"


class TextToSpeech:
    """Speech for an answer: edge-tts neural voices (MP3) first, then gTTS (MP3), then the offline engine (WAV,
    e.g. Windows SAPI) when one is given; None if every engine fails."""

    def __init__(
        self,
        voices: dict[str, str] | None = None,
        rate: str = "+0%",
        max_chars: int = 1800,
        timeout_s: float = 20.0,
        communicate_factory: CommunicateFactory | None = None,
        fallback: FallbackSynth | None = gtts_synthesize,
        grace_s: float = 5.0,
        offline: OfflineSynth | None = None,
        offline_cooldown_s: float = 60.0,
    ) -> None:
        self.voices = voices or dict(VOICES)
        self.rate = rate
        self.max_chars = max_chars
        self.timeout_s = timeout_s
        self.grace_s = grace_s  # extra time past timeout_s before a stuck edge-tts worker is abandoned
        self.fallback = fallback
        self.offline = offline
        self.offline_cooldown_s = offline_cooldown_s
        self._online_retry_at = 0.0  # monotonic time before which the online engines are skipped
        self._factory: CommunicateFactory = communicate_factory or edge_tts.Communicate  # type: ignore[assignment]
        # edge-tts runs on its own event loop in a worker thread, so a stalled websocket (or a hung DNS lookup
        # during loop shutdown) can never block the caller past the deadline.
        self._edge_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="edge-tts")

    def _resolve(self, text: str, language: str | None) -> tuple[str, str, str]:
        spoken = clean_for_speech(text)
        spoken, _ = truncate_at_sentence(spoken, self.max_chars)
        lang = language if language in self.voices else detect_language(spoken)
        return spoken, self.voices[lang], lang

    def prepare(self, text: str, language: str | None = None) -> tuple[str, str]:
        """(speech text, voice) for an answer; the language is detected from the text when not given."""
        spoken, voice, _ = self._resolve(text, language)
        return spoken, voice

    async def _edge_stream(self, spoken: str, voice: str) -> bytes:
        communicate = self._factory(spoken, voice, rate=self.rate, connect_timeout=10, receive_timeout=10)
        audio = bytearray()
        async with asyncio.timeout(self.timeout_s):
            async for chunk in communicate.stream():
                if chunk.get("type") == "audio" and chunk.get("data"):
                    audio.extend(chunk["data"])
        return bytes(audio)

    def _edge(self, spoken: str, voice: str) -> bytes | None:
        try:
            future = self._edge_pool.submit(asyncio.run, self._edge_stream(spoken, voice))
            audio = future.result(timeout=self.timeout_s + self.grace_s)
        except FutureTimeout:
            log.warning("edge-tts stalled for %.0fs; falling back", self.timeout_s + self.grace_s)
            return None
        except Exception as exc:  # network service: never let speech break the chat reply
            log.warning("edge-tts failed (%s: %s); falling back", type(exc).__name__, exc)
            return None
        if not is_mp3(audio):
            log.warning("edge-tts returned no valid MP3 (%d bytes); falling back", len(audio))
            return None
        return audio

    def _fallback(self, spoken: str, lang: str) -> bytes | None:
        if self.fallback is None:
            return None
        try:
            audio = self.fallback(spoken, lang)
        except Exception as exc:
            log.warning("gTTS fallback failed (%s: %s); returning no audio", type(exc).__name__, exc)
            return None
        if not is_mp3(audio):
            log.warning("gTTS fallback returned no valid MP3; returning no audio")
            return None
        return audio

    def _offline(self, spoken: str, lang: str) -> bytes | None:
        if self.offline is None:
            return None
        try:
            audio = self.offline(spoken, lang)
        except Exception as exc:
            log.warning("offline TTS failed (%s: %s); returning no audio", type(exc).__name__, exc)
            return None
        if not is_wav(audio):
            log.warning("offline TTS returned no valid WAV; returning no audio")
            return None
        return audio

    def synthesize_audio(self, text: str, language: str | None = None) -> SpeechAudio | None:
        """Speech plus which engine produced it. Blocking; safe from any thread, with or without an event loop."""
        spoken, voice, lang = self._resolve(text, language)
        if not spoken:
            return None
        online = self.offline is None or time.monotonic() >= self._online_retry_at
        if online:
            if (audio := self._edge(spoken, voice)) is not None:
                return SpeechAudio(audio, "edge-tts", voice, spoken)
            if (audio := self._fallback(spoken, lang)) is not None:
                log.info("TTS served by gTTS fallback (%s, %d bytes)", lang, len(audio))
                return SpeechAudio(audio, "gtts", f"gtts-{lang}", spoken)
            if self.offline is not None:  # probably no internet: go straight to the local voice for a while
                self._online_retry_at = time.monotonic() + self.offline_cooldown_s
        if (audio := self._offline(spoken, lang)) is not None:
            log.info("TTS served by the offline engine (%s, %d bytes)", lang, len(audio))
            return SpeechAudio(audio, "windows-sapi", f"sapi-{lang}", spoken, "audio/wav")
        return None

    def synthesize(self, text: str, language: str | None = None) -> bytes | None:
        result = self.synthesize_audio(text, language)
        return result.data if result else None

    async def asynthesize(self, text: str, language: str | None = None) -> bytes | None:
        return await asyncio.to_thread(self.synthesize, text, language)

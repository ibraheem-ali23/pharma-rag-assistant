"""Bilingual voice pipeline: speech-to-text (Gemini multimodal audio) and text-to-speech (edge-tts neural voices).

STT  audio bytes (WAV / MP3 / WEBM / OGG / FLAC) -> Gemini transcription in the spoken language
     (Egyptian Arabic, MSA or English, never translated) -> transcript + detected language.
TTS  answer text -> markdown/citation cleanup -> edge-tts (ar-EG-SalmaNeural / en-US-AriaNeural) -> MP3 bytes.
     Network or service failures return None so a chat reply is never lost because speech failed.

Verified against edge-tts 7.4.2: `Communicate(text, voice, *, rate=..., connect_timeout=..., receive_timeout=...)`,
`Communicate.stream()` yields `{"type": "audio", "data": bytes}` chunks; and google-genai 3.9.0
`types.Part.from_bytes(data=..., mime_type=...)` for inline audio.
"""
from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import edge_tts

from src.rag.llm import LLMClient, image_part
from src.rag.query_analyzer import Language, detect_language
from src.text_utils import truncate_at_sentence

log = logging.getLogger(__name__)

MAX_AUDIO_BYTES = 10 * 1024 * 1024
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
        "transcript": {"type": "string", "description": "verbatim transcript in the spoken language and script"},
        "language": {"type": "string", "enum": ["ar", "en"]},
        "no_speech": {"type": "boolean", "description": "true if the audio contains no intelligible speech"},
    },
    "required": ["transcript", "language", "no_speech"],
}

STT_PROMPT = """You are a medical speech transcriber for a bilingual (Arabic/English) drug-information assistant.
Transcribe the user's spoken question verbatim.
- Keep the language that was spoken: Egyptian colloquial Arabic or Modern Standard Arabic in Arabic script,
  English in Latin script. NEVER translate.
- Write drug and brand names the way they were spoken (an Arabic speaker saying "بروفين" stays in Arabic script;
  an English brand spoken inside an Arabic sentence may stay in Latin script).
- Add normal punctuation, including a question mark for questions. No commentary, no timestamps.
- If there is no intelligible speech, return an empty transcript and no_speech=true."""


class AudioError(ValueError):
    """The audio cannot be transcribed (empty, too large, unsupported format, or no speech)."""


@dataclass(frozen=True)
class Transcription:
    text: str
    language: Language
    mime_type: str


# ----------------------------------------------------------------------------- format detection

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
    raise AudioError("unsupported audio format (use WAV, MP3, WEBM, OGG or FLAC)")


# ----------------------------------------------------------------------------- speech-to-text

class SpeechToText:
    """Transcribes Arabic (Egyptian / MSA) and English speech with the project's Gemini client.

    `llm` may be a client or a zero-argument provider, so the Gemini client (and its API key) is only
    needed when audio is actually transcribed. Quota/LLM errors propagate as `LLMQuotaError` / `LLMError`.
    """

    def __init__(self, llm: LLMClient | Callable[[], LLMClient]) -> None:
        self._llm = llm

    @property
    def llm(self) -> LLMClient:
        return self._llm if hasattr(self._llm, "generate_json") else self._llm()  # type: ignore[operator,return-value]

    def transcribe(self, data: bytes, filename: str = "", content_type: str | None = None) -> Transcription:
        if not data:
            raise AudioError("empty audio recording")
        if len(data) > MAX_AUDIO_BYTES:
            raise AudioError(f"audio too large ({len(data) / 1e6:.1f} MB > {MAX_AUDIO_BYTES / 1e6:.0f} MB)")
        mime = resolve_audio_mime(data, filename, content_type)
        out = self.llm.generate_json(
            STT_PROMPT, [image_part(data, mime), "Transcribe this audio question."], TRANSCRIPTION_SCHEMA
        )
        text = re.sub(r"\s+", " ", str(out.get("transcript", ""))).strip()
        if not text or out.get("no_speech"):
            raise AudioError("no speech was detected in the recording")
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


# ----------------------------------------------------------------------------- text-to-speech

class _Communicator(Protocol):
    def stream(self) -> AsyncIterator[dict[str, Any]]: ...


CommunicateFactory = Callable[..., _Communicator]


class TextToSpeech:
    """edge-tts neural speech. Returns MP3 bytes, or None when synthesis fails (network, service, timeout)."""

    def __init__(
        self,
        voices: dict[str, str] | None = None,
        rate: str = "+0%",
        max_chars: int = 1800,
        timeout_s: float = 45.0,
        communicate_factory: CommunicateFactory | None = None,
    ) -> None:
        self.voices = voices or dict(VOICES)
        self.rate = rate
        self.max_chars = max_chars
        self.timeout_s = timeout_s
        self._factory: CommunicateFactory = communicate_factory or edge_tts.Communicate  # type: ignore[assignment]

    def prepare(self, text: str, language: str | None = None) -> tuple[str, str]:
        """(speech text, voice) for an answer; the language is detected from the text when not given."""
        spoken = clean_for_speech(text)
        spoken, _ = truncate_at_sentence(spoken, self.max_chars)
        lang = language if language in self.voices else detect_language(spoken)
        return spoken, self.voices[lang]

    async def asynthesize(self, text: str, language: str | None = None) -> bytes | None:
        spoken, voice = self.prepare(text, language)
        if not spoken:
            return None
        try:
            communicate = self._factory(spoken, voice, rate=self.rate, connect_timeout=10, receive_timeout=30)
            audio = bytearray()
            async with asyncio.timeout(self.timeout_s):
                async for chunk in communicate.stream():
                    if chunk.get("type") == "audio" and chunk.get("data"):
                        audio.extend(chunk["data"])
            return bytes(audio) or None
        except Exception as exc:  # edge-tts is a network service: never let speech break the chat reply
            log.warning("TTS failed (%s: %s); returning no audio", type(exc).__name__, exc)
            return None

    def synthesize(self, text: str, language: str | None = None) -> bytes | None:
        """Blocking wrapper, safe to call from sync code and from threads with or without an event loop."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.asynthesize(text, language))
        with ThreadPoolExecutor(max_workers=1) as pool:  # a loop is already running in this thread
            return pool.submit(asyncio.run, self.asynthesize(text, language)).result()

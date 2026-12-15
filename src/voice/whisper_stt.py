"""Local speech-to-text with faster-whisper (CTranslate2, int8 on CPU; no PyTorch).

The model is downloaded once into .cache/whisper and loaded lazily, exactly once per process (thread-safe), so
voice requests after the first (or after `load()` at startup) pay only for decoding. Whisper detects the spoken
language itself; PharmaLens only serves Arabic and English, so a recording detected as another language (e.g.
Persian or Urdu for Egyptian Arabic) is decoded again as the more likely of the two.

Verified against faster-whisper 1.2.1: `WhisperModel(size, device=, compute_type=, cpu_threads=, download_root=)`,
`model.transcribe(audio, language=, beam_size=, vad_filter=, condition_on_previous_text=)` ->
(segments generator, TranscriptionInfo(language, language_probability, all_language_probs, duration)),
and PyAV 19.1 (`av.open`, `container.decode(audio=0)`, `av.AudioFifo`, `av.AudioResampler(format=, layout=, rate=)`).
Audio is decoded here rather than with `faster_whisper.decode_audio`, which passes `metadata_errors=` to `av.open`:
PyAV 19 (the release with Python 3.14 wheels) no longer accepts that argument.
"""
from __future__ import annotations

import io
import itertools
import logging
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.config import WHISPER_CACHE_DIR

log = logging.getLogger(__name__)

SUPPORTED_LANGUAGES: tuple[str, ...] = ("ar", "en")
SAMPLE_RATE = 16000


@dataclass(frozen=True)
class RawTranscript:
    """What a speech recogniser heard, before PharmaLens' cleanup and validation."""

    text: str
    language: str | None = None
    no_speech: bool = False
    seconds: float = 0.0


class AudioDecodeError(ValueError):
    """The bytes could not be decoded as audio."""


def _valid_frames(frames: Iterator[Any]) -> Iterator[Any]:
    import av

    while True:
        try:
            yield next(frames)
        except StopIteration:
            return
        except av.error.InvalidDataError:  # skip a corrupt packet, keep the rest of the recording
            continue


def decode_audio_bytes(data: bytes, sampling_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Any supported container (WAV / MP3 / WEBM / OGG / FLAC) -> mono float32 PCM at 16 kHz (PyAV)."""
    import av

    resampler = av.AudioResampler(format="s16", layout="mono", rate=sampling_rate)
    fifo = av.AudioFifo()
    chunks: list[np.ndarray] = []
    try:
        with av.open(io.BytesIO(data), mode="r") as container:
            for frame in _valid_frames(container.decode(audio=0)):
                frame.pts = None  # recordings from browsers often carry odd timestamps
                fifo.write(frame)
            grouped = [fifo.read()] if fifo.samples > 0 else []
            for out in itertools.chain.from_iterable(resampler.resample(f) for f in [*grouped, None]):
                chunks.append(out.to_ndarray().reshape(-1))
    except Exception as exc:  # PyAV raises many error types for corrupt/unknown containers
        raise AudioDecodeError(str(exc)) from exc
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def best_supported_language(all_probs: list[tuple[str, float]] | None, detected: str) -> str:
    """The detected language if PharmaLens supports it, else the likelier of Arabic / English."""
    if detected in SUPPORTED_LANGUAGES:
        return detected
    probs = dict(all_probs or [])
    return max(SUPPORTED_LANGUAGES, key=lambda lang: probs.get(lang, 0.0))


class WhisperTranscriber:
    """faster-whisper speech recogniser for Arabic (Egyptian / MSA) and English questions."""

    name = "faster-whisper"

    def __init__(
        self,
        model_size: str = "tiny",
        compute_type: str = "int8",
        device: str = "cpu",
        beam_size: int = 1,
        cpu_threads: int = 0,
        download_root: Path = WHISPER_CACHE_DIR,
        model_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.model_size = model_size
        self.compute_type = compute_type
        self.device = device
        self.beam_size = max(1, beam_size)
        self.cpu_threads = cpu_threads
        self.download_root = download_root
        self._factory = model_factory
        self._model: Any = None
        self._lock = threading.Lock()

    @property
    def label(self) -> str:
        return f"faster-whisper {self.model_size} ({self.compute_type})"

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> float:
        """Load (downloading on first use) the model once; returns the seconds it took (0 if already loaded)."""
        if self._model is not None:
            return 0.0
        with self._lock:
            if self._model is not None:
                return 0.0
            t0 = time.perf_counter()
            factory = self._factory
            if factory is None:
                from faster_whisper import WhisperModel

                factory = WhisperModel
                self.download_root.mkdir(parents=True, exist_ok=True)
            self._model = factory(self.model_size, device=self.device, compute_type=self.compute_type,
                                  cpu_threads=self.cpu_threads, download_root=str(self.download_root))
            seconds = round(time.perf_counter() - t0, 2)
            log.info("loaded %s in %.1fs", self.label, seconds)
            return seconds

    def transcribe_audio(self, data: bytes, mime: str) -> RawTranscript:
        t0 = time.perf_counter()
        self.load()
        audio = decode_audio_bytes(data)
        if audio.size < SAMPLE_RATE // 4:
            return RawTranscript("", None, no_speech=True, seconds=round(time.perf_counter() - t0, 2))
        text, info = self._run(audio, language=None)
        language = best_supported_language(info.all_language_probs, info.language)
        if language != info.language:
            log.info("whisper detected %r (p=%.2f); decoding again as %r", info.language, info.language_probability,
                     language)
            text, info = self._run(audio, language=language)
        seconds = round(time.perf_counter() - t0, 2)
        log.info("whisper %s: %.1fs audio -> %d chars (%s) in %.2fs", self.model_size, info.duration, len(text),
                 language, seconds)
        return RawTranscript(text=text, language=language, no_speech=not text, seconds=seconds)

    def _run(self, audio: np.ndarray, language: str | None) -> tuple[str, Any]:
        segments, info = self._model.transcribe(
            audio, language=language, beam_size=self.beam_size, vad_filter=True,
            condition_on_previous_text=False,
        )
        return " ".join(seg.text.strip() for seg in segments).strip(), info

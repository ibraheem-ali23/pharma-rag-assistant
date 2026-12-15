"""Offline text-to-speech with Windows SAPI 5 (via comtypes): works with Wi-Fi switched off.

Besides the classic desktop voices, SAPI can drive the Windows OneCore voices when its token category points at
their registry key; that is where Windows keeps the Arabic voice (Microsoft Hoda, ar-EG) and the newer English
ones. Speech is rendered into a memory stream (22 kHz 16-bit mono PCM) and returned as WAV bytes.

COM objects are apartment-bound, so all SAPI work runs on one dedicated, COM-initialised worker thread.
Verified with comtypes 1.5.0 on Windows 11 (SAPI.SpObjectTokenCategory / SpVoice / SpMemoryStream).
"""
from __future__ import annotations

import io
import logging
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
from typing import Any

log = logging.getLogger(__name__)

VOICE_CATEGORIES: tuple[str, ...] = (
    r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech_OneCore\Voices",
    r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech\Voices",
)
PRIMARY_LANGUAGE_ID: dict[str, int] = {"ar": 0x01, "en": 0x09}  # low 10 bits of a Windows LCID
SAFT_22KHZ_16BIT_MONO = 22
SAMPLE_RATE, SAMPLE_WIDTH = 22050, 2


class SapiUnavailableError(RuntimeError):
    pass


def lcid_language(attribute: str) -> int | None:
    """'0c01' / '409;9' (SAPI Language attribute) -> primary language id (0x01 Arabic, 0x09 English)."""
    first = (attribute or "").split(";")[0].strip()
    try:
        return int(first, 16) & 0x3FF
    except ValueError:
        return None


def pcm_to_wav(pcm: bytes, sample_rate: int = SAMPLE_RATE, sample_width: int = SAMPLE_WIDTH) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(sample_width)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


def _init_com() -> None:
    import comtypes

    comtypes.CoInitialize()


class SapiSynthesizer:
    """(text, 'ar' | 'en') -> WAV bytes using the installed Windows voices. Raises if no matching voice."""

    name = "windows-sapi"

    def __init__(self, rate: int = 0) -> None:
        if sys.platform != "win32":
            raise SapiUnavailableError("Windows SAPI is only available on Windows")
        self.rate = rate  # SAPI rate -10..10
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sapi", initializer=_init_com)
        self._voices: dict[str, Any] | None = None

    def __call__(self, text: str, language: str) -> bytes:
        return self.synthesize(text, language)

    def synthesize(self, text: str, language: str) -> bytes:
        return self._pool.submit(self._speak, text, language).result(timeout=60)

    def voice_names(self) -> dict[str, str]:
        """{'ar': 'Microsoft Hoda - Arabic (Egypt)', 'en': ...} for the voices that will be used."""
        return self._pool.submit(lambda: {k: v.GetDescription() for k, v in self._find_voices().items()}).result(30)

    # -- runs on the COM worker thread only
    def _find_voices(self) -> dict[str, Any]:
        if self._voices is None:
            import comtypes.client as cc

            found: dict[str, Any] = {}
            for path in VOICE_CATEGORIES:
                category = cc.CreateObject("SAPI.SpObjectTokenCategory")
                try:
                    category.SetId(path, False)
                    tokens = category.EnumerateTokens()
                except Exception as exc:  # category missing on this Windows edition
                    log.debug("SAPI voice category %s unavailable: %s", path, exc)
                    continue
                for i in range(tokens.Count):
                    token = tokens.Item(i)
                    lang_id = lcid_language(token.GetAttribute("Language"))
                    for lang, wanted in PRIMARY_LANGUAGE_ID.items():
                        if lang_id == wanted and lang not in found:
                            found[lang] = token
            self._voices = found
            log.info("SAPI voices: %s", {k: v.GetDescription() for k, v in found.items()})
        return self._voices

    def _speak(self, text: str, language: str) -> bytes:
        import comtypes.client as cc

        token = self._find_voices().get("ar" if language == "ar" else "en")
        if token is None:
            raise SapiUnavailableError(f"no installed Windows voice for language {language!r}")
        voice = cc.CreateObject("SAPI.SpVoice")
        voice.Voice = token
        voice.Rate = self.rate
        stream = cc.CreateObject("SAPI.SpMemoryStream")
        fmt = stream.Format
        fmt.Type = SAFT_22KHZ_16BIT_MONO
        stream.Format = fmt
        voice.AudioOutputStream = stream
        voice.Speak(text, 0)  # SVSFDefault: synchronous
        pcm = bytes(stream.GetData())
        if not pcm:
            raise SapiUnavailableError("SAPI produced no audio")
        return pcm_to_wav(pcm)


def default_offline_synth() -> SapiSynthesizer | None:
    """The offline TTS engine for this machine, or None where Windows SAPI is unavailable."""
    try:
        return SapiSynthesizer()
    except (SapiUnavailableError, ImportError) as exc:
        log.info("offline TTS unavailable: %s", exc)
        return None

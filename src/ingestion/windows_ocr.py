"""Local OCR for leaflet photos and scanned PDF pages with the OCR engine built into Windows (Windows.Media.Ocr).

Nothing is downloaded: Windows ships the recognisers (here ar-SA and en-US; more via Settings > Language). The
WinRT API is driven by `windows_ocr.ps1` in a PowerShell subprocess, which returns every word with its position.

Two engine quirks are handled here, in testable Python:
* the Arabic engine returns the words of an Arabic line in left-to-right (visual) order -> re-sorted right-to-left;
* the Arabic engine garbles punctuation in Latin lines and the English engine skips Arabic lines entirely ->
  Arabic lines come from the Arabic engine, Latin lines from the English engine, merged top to bottom.
"""
from __future__ import annotations

import io
import json
import logging
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from src.text_utils import contains_arabic

log = logging.getLogger(__name__)

SCRIPT_PATH: Path = Path(__file__).with_name("windows_ocr.ps1")
DEFAULT_LANGUAGES: tuple[str, ...] = ("ar-SA", "en-US")
MAX_SIDE = 4000  # Windows OCR rejects images above OcrEngine.MaxImageDimension (10000 px); keep a safe margin

Runner = Callable[[Path, tuple[str, ...]], list[dict[str, Any]]]


class OcrUnavailableError(RuntimeError):
    """Windows OCR cannot run here (not Windows, PowerShell missing, or the engine failed)."""


@dataclass(frozen=True)
class OcrLine:
    text: str
    y: int
    height: int
    arabic: bool


def _as_list(value: Any) -> list[Any]:
    """PowerShell 5.1's ConvertTo-Json turns one-element arrays into a bare object: undo that."""
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _line_from_words(words: list[dict[str, Any]]) -> OcrLine | None:
    words = [w for w in words if isinstance(w, dict) and str(w.get("text", "")).strip()]
    if not words:
        return None
    arabic = contains_arabic(" ".join(str(w["text"]) for w in words))
    ordered = sorted(words, key=lambda w: int(w.get("x", 0)), reverse=arabic)  # Arabic reads right-to-left
    return OcrLine(text=" ".join(str(w["text"]).strip() for w in ordered),
                   y=min(int(w.get("y", 0)) for w in words),
                   height=max(int(w.get("h", 0)) for w in words),
                   arabic=arabic)


def merge_bilingual(results: list[dict[str, Any]]) -> str:
    """Per-language engine output -> one reading-order text (Arabic lines from the Arabic engine, the rest from
    the English one; when only one engine ran, it is used for everything)."""
    by_lang: dict[str, list[OcrLine]] = {}
    for entry in _as_list(results):
        lang = str(entry.get("language", ""))[:2].lower()
        lines = [_line_from_words(_as_list(line.get("words"))) for line in _as_list(entry.get("lines"))
                 if isinstance(line, dict)]
        by_lang[lang] = [ln for ln in lines if ln is not None]

    ar, en = by_lang.get("ar"), by_lang.get("en")
    if ar is None or en is None:
        merged = ar if ar is not None else (en or [])
    else:
        arabic_lines = [ln for ln in ar if ln.arabic]

        def overlaps_arabic(line: OcrLine) -> bool:
            return any(abs(line.y - a.y) <= max(line.height, a.height, 1) / 2 for a in arabic_lines)

        merged = arabic_lines + [ln for ln in en if not ln.arabic and not overlaps_arabic(ln)]
    return "\n".join(ln.text for ln in sorted(merged, key=lambda ln: ln.y))


def _powershell() -> str | None:
    return shutil.which("powershell") or shutil.which("pwsh")


def _run_script(image_path: Path, languages: tuple[str, ...], timeout_s: float = 90.0) -> list[dict[str, Any]]:
    exe = _powershell()
    if exe is None:
        raise OcrUnavailableError("PowerShell was not found")
    cmd = [exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(SCRIPT_PATH),
           "-ImagePath", str(image_path), "-Languages", ",".join(languages)]
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout_s, creationflags=flags)
    except subprocess.TimeoutExpired as exc:
        raise OcrUnavailableError(f"Windows OCR timed out after {timeout_s:.0f}s") from exc
    if proc.returncode != 0:
        raise OcrUnavailableError(f"Windows OCR failed: {proc.stderr.decode('utf-8', 'replace')[:300]}")
    out = proc.stdout.decode("utf-8-sig", "replace").strip()
    data = json.loads(out) if out else []
    return data if isinstance(data, list) else [data]


def to_png(image: bytes) -> bytes:
    """Any supported photo -> RGB PNG Windows can decode, capped at MAX_SIDE px."""
    img = Image.open(io.BytesIO(image))
    img.load()
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "PNG")
    return buf.getvalue()


class WindowsOcr:
    """`recognize(images) -> text` with the built-in Windows OCR engines (Arabic + English)."""

    name = "windows-ocr"

    def __init__(self, languages: tuple[str, ...] = DEFAULT_LANGUAGES, runner: Runner | None = None) -> None:
        self.languages = languages
        self._runner: Runner = runner or _run_script

    @property
    def label(self) -> str:
        return f"Windows OCR ({', '.join(self.languages)})"

    def recognize(self, images: list[bytes]) -> str:
        pages: list[str] = []
        with tempfile.TemporaryDirectory(prefix="pharmalens-ocr-") as tmp:
            for i, image in enumerate(images, 1):
                path = Path(tmp) / f"page{i}.png"
                path.write_bytes(to_png(image))
                text = merge_bilingual(self._runner(path, self.languages))
                log.info("Windows OCR page %d/%d: %d chars", i, len(images), len(text))
                if text.strip():
                    pages.append(text)
        return "\n\n".join(pages)


def default_ocr() -> WindowsOcr | None:
    """The local OCR engine for this machine, or None where Windows OCR is unavailable."""
    if sys.platform != "win32" or _powershell() is None or not SCRIPT_PATH.is_file():
        log.info("local OCR unavailable on this platform")
        return None
    return WindowsOcr()

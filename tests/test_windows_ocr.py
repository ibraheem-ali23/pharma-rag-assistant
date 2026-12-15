"""Local OCR: merging the Windows Arabic and English OCR engines into one reading-order text."""
from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from src.ingestion.windows_ocr import (
    OcrUnavailableError, WindowsOcr, default_ocr, merge_bilingual, to_png,
)


def line(*words: tuple[str, int], y: int, h: int = 20) -> dict[str, Any]:
    return {"words": [{"text": t, "x": x, "y": y, "h": h} for t, x in words]}


# What Windows OCR returns for a bilingual leaflet: the Arabic engine gives Arabic words left-to-right and
# garbles Latin punctuation; the English engine skips the Arabic lines.
AR_ENGINE = {"language": "ar-SA", "lines": [
    line(("MOTILIUM", 37), ("10", 190), ("mg", 230), y=36),
    line((":Dosage", 37), ("one", 157), ("tablet", 215), y=96),
    line(("والقيء", 708), ("الغثيان", 776), ("علاج", 844), ("الاستعمال:", 902), ("دواعى", 1004), y=174),
    line(("يوميا", 711), ("مرات", 780), ("ثلاث", 850), ("قرص", 920), ("الجرعة:", 980), y=246),
]}
EN_ENGINE = {"language": "en-US", "lines": [
    line(("MOTILIUM", 37), ("10", 190), ("mg", 230), y=36),
    line(("Dosage:", 37), ("one", 157), ("tablet", 215), y=96),
    line(("Storage:", 37), ("below", 160), ("30", 250), ("C.", 290), y=400),
]}


def test_merge_takes_arabic_lines_from_the_arabic_engine_in_right_to_left_order() -> None:
    assert merge_bilingual([AR_ENGINE, EN_ENGINE]).splitlines() == [
        "MOTILIUM 10 mg",
        "Dosage: one tablet",                           # Latin lines from the English engine (clean punctuation)
        "دواعى الاستعمال: علاج الغثيان والقيء",          # Arabic words re-ordered right-to-left
        "الجرعة: قرص ثلاث مرات يوميا",
        "Storage: below 30 C.",
    ]


def test_merge_drops_english_fragments_of_mixed_arabic_lines() -> None:
    ar = {"language": "ar-SA", "lines": [line(("آمن؟", 100), ("Concor", 200), ("هل", 320), y=50)]}
    en = {"language": "en-US", "lines": [line(("Concor", 200), y=52)]}
    assert merge_bilingual([ar, en]) == "هل Concor آمن؟"


def test_merge_with_a_single_engine_and_powershell_quirks() -> None:
    # ConvertTo-Json (PowerShell 5.1) collapses one-element arrays into a bare object
    single = {"language": "ar-SA", "lines": {"words": {"text": "الجرعة", "x": 5, "y": 5, "h": 10}}}
    assert merge_bilingual(single) == "الجرعة"  # type: ignore[arg-type]
    assert merge_bilingual([EN_ENGINE]).splitlines()[0] == "MOTILIUM 10 mg"
    assert merge_bilingual([]) == "" and merge_bilingual([{"language": "en-US", "lines": []}]) == ""


def test_recognize_runs_once_per_page_and_joins_pages(tmp_path: Path) -> None:
    seen: list[tuple[bytes, tuple[str, ...]]] = []

    def runner(path: Path, languages: tuple[str, ...]) -> list[dict[str, Any]]:
        seen.append((path.read_bytes()[:4], languages))
        return [EN_ENGINE] if len(seen) == 1 else []

    buf = io.BytesIO()
    Image.new("RGB", (40, 20), "white").save(buf, "JPEG")
    text = WindowsOcr(runner=runner).recognize([buf.getvalue(), buf.getvalue()])
    assert text.splitlines()[0] == "MOTILIUM 10 mg" and len(seen) == 2
    assert seen[0] == (b"\x89PNG", ("ar-SA", "en-US"))         # every page is handed over as PNG


def test_to_png_caps_huge_images() -> None:
    buf = io.BytesIO()
    Image.new("RGB", (9000, 300), "white").save(buf, "PNG")
    assert max(Image.open(io.BytesIO(to_png(buf.getvalue()))).size) == 4000


def test_runner_errors_surface_as_ocr_unavailable() -> None:
    def broken(path: Path, languages: tuple[str, ...]) -> list[dict[str, Any]]:
        raise OcrUnavailableError("Windows OCR failed")

    buf = io.BytesIO()
    Image.new("RGB", (40, 20), "white").save(buf, "PNG")
    with pytest.raises(OcrUnavailableError):
        WindowsOcr(runner=broken).recognize([buf.getvalue()])


@pytest.mark.skipif(sys.platform != "win32", reason="Windows built-in OCR")
def test_real_windows_ocr_reads_english_text() -> None:
    from PIL import ImageDraw, ImageFont

    img = Image.new("RGB", (900, 160), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 34)
    except OSError:
        font = ImageFont.load_default()
    draw.text((20, 20), "Dosage: maximum 30 mg per day", fill="black", font=font)
    draw.text((20, 90), "Storage: below 30 C", fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    ocr = default_ocr()
    assert ocr is not None and ocr.label == "Windows OCR (ar-SA, en-US)"
    text = ocr.recognize([buf.getvalue()])
    assert "maximum 30 mg per day" in text and "Storage" in text

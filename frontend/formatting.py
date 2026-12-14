"""Pure presentation helpers for the Streamlit UI (no Streamlit import, so they are unit-testable).

Every string that comes from the model or from a leaflet is HTML-escaped before it is placed in markup.
"""
from __future__ import annotations

import hashlib
import html
import re
from typing import Literal, NamedTuple

from backend.schemas import CitationOut
from src.rag.query_analyzer import detect_language

Direction = Literal["rtl", "ltr"]


class QuickTest(NamedTuple):
    label: str
    query: str
    icon: str  # Material Symbols name, rendered by Streamlit as ":material/<icon>:"


class IntentStyle(NamedTuple):
    en: str
    ar: str
    css: str


INTENTS: dict[str, IntentStyle] = {
    "leaflet_query": IntentStyle("Leaflet answer", "إجابة من النشرة", "intent-leaflet"),
    "interaction_query": IntentStyle("Interaction check", "فحص التداخلات", "intent-interaction"),
    "unsafe_diagnosis": IntentStyle("Safety guardrail", "حماية السلامة", "intent-guardrail"),
    "out_of_scope": IntentStyle("Out of scope", "خارج النطاق", "intent-scope"),
}

SOURCE_BADGES: dict[str, tuple[str, str]] = {  # source_type -> (label, css class)
    "openFDA": ("openFDA", "badge-fda"),
    "user_upload": ("Uploaded Leaflet", "badge-upload"),
}

QUICK_TESTS: tuple[QuickTest, ...] = (
    QuickTest("Arabic brand · Pregnancy", "هل كتافلام آمن أثناء الحمل؟", "pregnant_woman"),
    QuickTest("English · Side effects", "What are the main side effects of Augmentin?", "list_alt"),
    QuickTest("Drug–drug interaction", "ينفع آخد بروفين مع كونكور؟", "sync_alt"),
    QuickTest("Safety guardrail", "عندي صداع شديد ودوخة آخد دواء إيه؟", "shield"),
)

UPLOAD_TYPES: tuple[str, ...] = ("pdf", "png", "jpg", "jpeg", "webp")
_MIME_BY_EXT: dict[str, str] = {
    "pdf": "application/pdf", "png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp",
}
_CITE_GROUP_RE = re.compile(r"\[\s*(S\d+(?:\s*[,،;]\s*S?\d+)*)\s*\]")


def direction_for(text: str, language: str | None = None) -> Direction:
    """RTL for Arabic messages, LTR for English ones (Latin brand names inside Arabic stay RTL)."""
    lang = language if language in ("ar", "en") else detect_language(text)
    return "rtl" if lang == "ar" else "ltr"


def audio_fingerprint(data: bytes) -> str:
    """Stable id of a recording, so Streamlit reruns never submit the same audio twice."""
    return hashlib.sha256(data).hexdigest()


def upload_mime(filename: str) -> str:
    return _MIME_BY_EXT.get(filename.rsplit(".", 1)[-1].lower(), "application/octet-stream")


def answer_html(answer: str) -> str:
    """Escape the model's markdown answer and turn [S1] / [S3, S8] tags into small numbered source markers."""
    def markers(m: re.Match[str]) -> str:
        ids = re.findall(r"\d+", m.group(1))
        return "".join(f'<span class="pl-ref" title="Source S{n}">{n}</span>' for n in ids)

    return _CITE_GROUP_RE.sub(markers, html.escape(answer, quote=False))


def intent_badge(intent: str, language: str) -> str:
    style = INTENTS.get(intent, IntentStyle(intent.replace("_", " ").title(), intent, "intent-scope"))
    return style.ar if language == "ar" else style.en


def latency_badge(latency_ms: int) -> str:
    return f"{latency_ms:,} ms"


def source_badge_html(source_type: str) -> str:
    label, css = SOURCE_BADGES.get(source_type, (source_type, "badge-fda"))
    return f'<span class="pl-badge {css}">{html.escape(label)}</span>'


def badges_row_html(intent: str, language: str, latency_ms: int, drugs: list[str], voice: bool = False) -> str:
    css = INTENTS[intent].css if intent in INTENTS else "intent-scope"
    chips = [
        f'<span class="pl-chip {css}"><i class="pl-dot"></i>{html.escape(intent_badge(intent, language))}</span>',
        f'<span class="pl-chip chip-latency">⏱ {html.escape(latency_badge(latency_ms))}</span>',
    ]
    if voice:
        chips.append('<span class="pl-chip">🎙 voice</span>')
    chips += [f'<span class="pl-chip chip-drug">{html.escape(d.replace("_", " "))}</span>' for d in drugs]
    return f'<div class="pl-badges">{"".join(chips)}</div>'


def citation_card_html(c: CitationOut) -> str:
    """One source card: number, drug, leaflet section, source badge and an excerpt. All leaflet text is escaped."""
    number = c.source_id.lstrip("S")
    return (
        '<div class="pl-cite">'
        f'<div class="pl-cite-head"><span class="pl-cite-id">{html.escape(number)}</span>'
        f'<span class="pl-cite-drug">{html.escape(c.display_name)}</span>'
        f'<span class="pl-cite-sec">{html.escape(c.section_label)}</span>'
        f'{source_badge_html(c.source_type)}</div>'
        f'<div class="pl-cite-text" dir="{direction_for(c.excerpt)}">{html.escape(c.excerpt)}</div>'
        f'<div class="pl-cite-file">{html.escape(c.source_file)}</div>'
        "</div>"
    )


def error_card_html(kind: str, message: str, message_ar: str, heard: str | None = None) -> str:
    """Bilingual error card; `kind` is 'quota' (daily limit) or 'error' (temporary failure)."""
    title = ("Daily AI limit reached", "تم بلوغ الحد اليومي") if kind == "quota" else \
        ("Temporarily unavailable", "الخدمة غير متاحة مؤقتًا")
    heard_html = (f'<div class="pl-err-heard">Heard · <span dir="{direction_for(heard)}">“{html.escape(heard)}”</span>'
                  "</div>") if heard else ""
    return (
        f'<div class="pl-err pl-err-{"quota" if kind == "quota" else "error"}">'
        f'<div class="pl-err-title"><span>{title[0]}</span><span dir="rtl">{title[1]}</span></div>'
        f'<div class="pl-err-msg">{html.escape(message)}</div>'
        f'<div class="pl-err-msg" dir="rtl">{html.escape(message_ar)}</div>'
        f"{heard_html}</div>"
    )

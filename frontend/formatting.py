"""Pure presentation helpers for the Streamlit UI (no Streamlit import, so they are unit-testable)."""
from __future__ import annotations

import hashlib
import html
from typing import Literal

from backend.schemas import CitationOut
from src.rag.query_analyzer import detect_language

Direction = Literal["rtl", "ltr"]

INTENT_LABELS: dict[str, tuple[str, str, str]] = {  # intent -> (icon, English, Arabic)
    "leaflet_query": ("📄", "Leaflet answer", "إجابة من النشرة"),
    "interaction_query": ("🔀", "Interaction check", "فحص التداخلات"),
    "unsafe_diagnosis": ("🛡️", "Safety guardrail", "حماية السلامة"),
    "out_of_scope": ("🧭", "Out of scope", "خارج النطاق"),
}

SOURCE_BADGES: dict[str, tuple[str, str]] = {  # source_type -> (label, css class)
    "openFDA": ("openFDA", "badge-fda"),
    "user_upload": ("Uploaded Leaflet", "badge-upload"),
}

QUICK_TESTS: tuple[tuple[str, str], ...] = (
    ("🇪🇬 Arabic brand · pregnancy", "هل كتافلام آمن أثناء الحمل؟"),
    ("🇬🇧 English · side effects", "What are the main side effects of Augmentin?"),
    ("🔀 Multi-drug interaction", "ينفع آخد بروفين مع كونكور؟"),
    ("🛡️ Safety guardrail", "عندي صداع شديد ودوخة آخد دواء إيه؟"),
)

UPLOAD_TYPES: tuple[str, ...] = ("pdf", "png", "jpg", "jpeg", "webp")
_MIME_BY_EXT: dict[str, str] = {
    "pdf": "application/pdf", "png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp",
}


def direction_for(text: str, language: str | None = None) -> Direction:
    """RTL for Arabic messages, LTR for English ones (Latin brand names inside Arabic stay RTL)."""
    lang = language if language in ("ar", "en") else detect_language(text)
    return "rtl" if lang == "ar" else "ltr"


def audio_fingerprint(data: bytes) -> str:
    """Stable id of a recording, so Streamlit reruns never submit the same audio twice."""
    return hashlib.sha256(data).hexdigest()


def upload_mime(filename: str) -> str:
    return _MIME_BY_EXT.get(filename.rsplit(".", 1)[-1].lower(), "application/octet-stream")


def intent_badge(intent: str, language: str) -> str:
    icon, en, ar = INTENT_LABELS.get(intent, ("💬", intent.replace("_", " ").title(), intent))
    return f"{icon} {ar if language == 'ar' else en}"


def latency_badge(latency_ms: int) -> str:
    return f"⏱ {latency_ms:,} ms"


def source_badge_html(source_type: str) -> str:
    label, css = SOURCE_BADGES.get(source_type, (source_type, "badge-fda"))
    return f'<span class="pl-badge {css}">{html.escape(label)}</span>'


def badges_row_html(intent: str, language: str, latency_ms: int, drugs: list[str], voice: bool = False) -> str:
    chips = [f'<span class="pl-chip">{html.escape(intent_badge(intent, language))}</span>',
             f'<span class="pl-chip chip-latency">{html.escape(latency_badge(latency_ms))}</span>']
    if voice:
        chips.append('<span class="pl-chip">🎙️ voice</span>')
    chips += [f'<span class="pl-chip chip-drug">💊 {html.escape(d.replace("_", " "))}</span>' for d in drugs]
    return f'<div class="pl-badges">{"".join(chips)}</div>'


def citation_card_html(c: CitationOut) -> str:
    """One source card: drug, leaflet section, source badge and an excerpt. All leaflet text is escaped."""
    direction = direction_for(c.excerpt)
    return (
        '<div class="pl-cite">'
        f'<div class="pl-cite-head"><span class="pl-cite-id">{html.escape(c.source_id)}</span>'
        f'<b>{html.escape(c.display_name)}</b><span class="pl-cite-sec">{html.escape(c.section_label)}</span>'
        f'{source_badge_html(c.source_type)}</div>'
        f'<div class="pl-cite-text" dir="{direction}">{html.escape(c.excerpt)}</div>'
        f'<div class="pl-cite-file">{html.escape(c.source_file)}</div>'
        "</div>"
    )

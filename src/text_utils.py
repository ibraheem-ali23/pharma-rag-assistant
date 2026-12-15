"""Text normalization helpers for English leaflet text and Arabic queries."""
from __future__ import annotations

import html
import re
import unicodedata

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"[ \t  -​]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")
# Leading section header such as "1 INDICATIONS AND USAGE" or "5 WARNINGS AND PRECAUTIONS".
_LEADING_HEADER_RE = re.compile(r"^(?:\d+(?:\.\d+)*\s+)?(?:[A-Z][A-Z&/,\-()]*\s+){1,8}(?=[A-Z][a-z])")

_ARABIC_DIACRITICS_RE = re.compile(r"[ؗ-ًؚ-ْٰـ]")  # harakat + tatweel
_ARABIC_CHAR_MAP = str.maketrans(
    {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ة": "ه", "ى": "ي", "ؤ": "و", "ئ": "ي", "گ": "ك", "ڤ": "ف", "پ": "ب"}
)
_ARABIC_RANGE_RE = re.compile(r"[؀-ۿ]")
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_PUNCT_RE = re.compile(r"[^\w\s]|_")  # also strips Arabic punctuation (؟ ، ؛)


_EMPTY_REF_RE = re.compile(r"\s*\(\s*\)")  # "[see Warnings and Precautions ( )]": label numbers lost upstream


def strip_empty_refs(text: str) -> str:
    """Drop the empty "( )" left where openFDA labels had cross-reference numbers such as (5.1)."""
    return _EMPTY_REF_RE.sub("", text)


def clean_leaflet_text(text: str) -> str:
    """Strip HTML, decode entities, normalize unicode and whitespace."""
    text = strip_empty_refs(html.unescape(_TAG_RE.sub(" ", text)))
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r", "\n").replace("•", "\n• ")
    text = _WS_RE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _MULTI_NL_RE.sub("\n\n", text).strip()
    return text


_KNOWN_HEADERS = (
    "INDICATIONS AND USAGE", "INDICATIONS & USAGE", "DOSAGE AND ADMINISTRATION", "CONTRAINDICATIONS",
    "WARNINGS AND PRECAUTIONS", "WARNINGS", "PRECAUTIONS", "GENERAL PRECAUTIONS", "DRUG INTERACTIONS",
    "ADVERSE REACTIONS", "PREGNANCY", "NURSING MOTHERS", "LACTATION", "HOW SUPPLIED/STORAGE AND HANDLING",
    "HOW SUPPLIED", "STORAGE AND HANDLING", "BOXED WARNING", "WARNING",
)
_KNOWN_HEADER_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\s+)?(?:" + "|".join(re.escape(h) for h in _KNOWN_HEADERS) + r")\b[:.]?\s+"
)


def strip_leading_header(text: str) -> str:
    """Remove a numbered section header (e.g. '1 INDICATIONS AND USAGE') at the start of a block."""
    stripped = _KNOWN_HEADER_RE.sub("", text, count=1)
    if stripped == text:
        stripped = _LEADING_HEADER_RE.sub("", text, count=1)
    return stripped.strip()


def truncate_at_sentence(text: str, max_chars: int) -> tuple[str, bool]:
    """Truncate to max_chars, cutting at the last sentence end. Returns (text, truncated)."""
    if len(text) <= max_chars:
        return text, False
    cut = text[:max_chars]
    last = max(cut.rfind(". "), cut.rfind(".\n"))
    if last > max_chars * 0.6:
        cut = cut[: last + 1]
    return cut.rstrip(), True


def contains_arabic(text: str) -> bool:
    return bool(_ARABIC_RANGE_RE.search(text))


def normalize_arabic(text: str) -> str:
    """Normalize Arabic orthographic variants (alef forms, taa marbuta, yaa) and drop diacritics."""
    text = _ARABIC_DIACRITICS_RE.sub("", text)
    return text.translate(_ARABIC_CHAR_MAP)


def normalize_for_match(text: str) -> str:
    """Lower-case, Arabic-normalized, whitespace-collapsed form used for dictionary lookups."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = normalize_arabic(text)
    text = _PUNCT_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    """Simple bilingual tokenizer used by BM25 and query analysis."""
    return _TOKEN_RE.findall(normalize_for_match(text))

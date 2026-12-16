"""Keeping the small local model's context short and its answers grounded.

* `trim_source` keeps the sentences of a leaflet chunk that matter for the question (driving -> drowsiness /
  machinery, empty stomach -> food, child -> age ranges, ...) within a character budget, so a 4-chunk prompt stays
  around 600 tokens and CPU prompt processing stays fast.
* `remove_unsupported_doses` drops any sentence that states a dose or amount (mg, ml, tablets, ...) whose number
  appears in none of the sources: a 1.5B model sometimes "remembers" a typical dose the leaflet never gave.
"""
from __future__ import annotations

import logging
import re

log = logging.getLogger(__name__)

_STOPWORDS = frozenset("""
a an the is are was were be been can could should would will may might do does did i me my it its it's this that
these those to of in on at for with about after before from by and or not no yes what which who how when where
why if take taking use using drug medicine medication tablet tablets please tell know
""".split())
_WORD_RE = re.compile(r"[a-z][a-z'\-]+")

# Everyday situations -> the words a leaflet uses for the rule that answers them.
SCENARIO_TERMS: dict[str, tuple[str, ...]] = {
    "driv": ("driv", "machinery", "drows", "alert", "vehicle", "dizz"),
    "car": ("driv", "machinery", "drows", "vehicle"),
    "sleep": ("drows", "sleep", "sedat"),
    "stomach": ("food", "meal", "stomach", "milk", "empty"),
    "food": ("food", "meal", "stomach", "milk"),
    "eat": ("food", "meal", "stomach"),
    "pregnan": ("pregnan", "fetal", "trimester", "weeks", "gestation", "breast"),
    "breast": ("breast", "nursing", "lactat", "milk"),
    "child": ("child", "years", "age", "pediatric", "under"),
    "kid": ("child", "years", "age", "pediatric"),
    "year": ("child", "years", "age", "adult"),
    "old": ("child", "years", "age", "elderly", "geriatric"),
    "miss": ("missed", "forget", "next dose", "skip"),
    "forg": ("missed", "forget", "next dose"),
    "alcohol": ("alcohol", "drinks", "liver"),
    "kidney": ("renal", "kidney", "creatinine"),
    "liver": ("liver", "hepat"),
    "how much": ("dose", "dosage", "mg", "daily", "every"),
    "dose": ("dose", "dosage", "mg", "daily", "every"),
}
# Everyday situations -> whole words a leaflet uses for the rule, added to the search query: "empty stomach" is
# answered by "take with food or milk", which plain similarity ranks below "stomach bleeding" warnings.
SCENARIO_QUERY: dict[str, str] = {
    "driv": "drowsiness driving machinery", "car": "drowsiness driving machinery",
    "stomach": "food meal milk", "food": "food meal milk", "eat": "food meal",
    "pregnan": "pregnancy pregnant", "breast": "breastfeeding nursing", "child": "children years age",
    "kid": "children years age", "year": "children adults years", "miss": "missed dose", "forg": "missed dose",
    "alcohol": "alcohol drinks", "kidney": "renal kidney", "liver": "liver hepatic",
}


def expand_query(text: str) -> str:
    """The leaflet words for the everyday situation in an (English) question, for retrieval."""
    low = text.lower()
    return " ".join(dict.fromkeys(w for cue, words in SCENARIO_QUERY.items() if cue in low for w in words.split()))


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?؟;])\s+|\n+|\s+•\s+|(?<=\))\s+(?=[A-Z])")


def focus_terms(*texts: str) -> list[str]:
    """Lower-case word stems (5 letters) of the question plus the leaflet words for its everyday situation."""
    text = " ".join(t for t in texts if t).lower()
    terms = [w[:5] for w in _WORD_RE.findall(text) if w not in _STOPWORDS and len(w) >= 3]
    for cue, extra in SCENARIO_TERMS.items():
        if cue in text:
            terms.extend(extra)
    return list(dict.fromkeys(terms))


def trim_source(text: str, terms: list[str], max_chars: int) -> str:
    """The most relevant sentences of `text` (kept in their original order) within `max_chars` characters."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    pieces = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text) if p and p.strip()]
    if len(pieces) == 1:
        return _best_window(text, terms, max_chars)

    def score(piece: str) -> int:
        low = piece.lower()
        return sum(1 for t in terms if t in low)

    ranked = sorted(range(len(pieces)), key=lambda i: (-score(pieces[i]), i))
    keep: list[int] = []
    used = 0
    for i in ranked:
        piece = pieces[i]
        if used + len(piece) + 1 > max_chars:
            continue
        keep.append(i)
        used += len(piece) + 1
    if not keep:  # every sentence is longer than the budget: take the best part of the best one
        return _best_window(pieces[ranked[0]], terms, max_chars)
    out = " ".join(pieces[i] for i in sorted(keep))
    return out + (" …" if len(keep) < len(pieces) else "")


def _best_window(text: str, terms: list[str], max_chars: int) -> str:
    """A run of words of at most `max_chars` characters containing the most question terms."""
    words = text.split()
    best, best_score, start = (0, 0), -1, 0
    length = 0
    for end, word in enumerate(words):
        length += len(word) + 1
        while length > max_chars and start < end:
            length -= len(words[start]) + 1
            start += 1
        window = " ".join(words[start:end + 1]).lower()
        s = sum(1 for t in terms if t in window)
        if s > best_score:
            best, best_score = (start, end + 1), s
    a, b = best
    return ("… " if a > 0 else "") + " ".join(words[a:b]) + (" …" if b < len(words) else "")


# ----------------------------------------------------------------------------- dose grounding

_DOSE_RE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(?:-|–|to|إلى|الى)?\s*(?:\d+(?:[.,]\d+)?)?\s*"
    r"(mg|mcg|µg|g|ml|mL|units?|tablets?|caplets?|capsules?|drops?|teaspoons?|ملغ|مجم|ملجم|مل|قرص|أقراص|كبسول)"
    r"(?![A-Za-z])", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_SENTENCE_RE = re.compile(r"[^.!?؟\n]+[.!?؟\n]*")


def _numbers(text: str) -> set[str]:
    return {n.replace(",", ".") for n in _NUMBER_RE.findall(text.translate(_ARABIC_DIGITS))}


def remove_unsupported_doses(answer: str, source_texts: list[str]) -> str:
    """Drop sentences stating an amount (e.g. "500 mg", "2 tablets") whose numbers no source contains."""
    known: set[str] = set()
    for t in source_texts:
        known |= _numbers(t)
    kept: list[str] = []
    dropped = False
    for sentence in _SENTENCE_RE.findall(answer):
        doses = _DOSE_RE.findall(sentence.translate(_ARABIC_DIGITS))
        amounts = {n.replace(",", ".") for n, _unit in doses}
        if amounts - known:
            dropped = True
            continue
        kept.append(sentence)
    if not dropped:
        return answer
    log.warning("removed a dose the sources do not state")
    return re.sub(r"[ \t]{2,}", " ", "".join(kept)).strip()

"""Arabic rendering of short English answers produced by the small local model.

The 1.5B local model reasons and cites reliably in English but mistranslates medical words when it writes Arabic
itself ("10 أطعمة" for "10 caplets"). For Arabic questions the engine therefore asks it for an English answer and
translates only that short answer:

1. Online, through `deep-translator`: Google Translate, then MyMemory (both free, no key). Only short texts are
   sent: the English answer and, for cross-lingual search, the user's Arabic question (`QueryTranslator`); never
   the leaflet text or any recording. Each has a hard timeout and, after a
   failure (offline, HTTP 429, daily quota), pauses for a while so an offline laptop does not wait on it every time.
2. `LocalAnswerTranslator` - offline fallback: the local model itself with a medical glossary, followed by
   `sanitize_arabic_medical`, which repairs known mistranslations and drops leftover English boilerplate.

Citation markers `[S1]` never go through a translator: the answer is split into sentences, each sentence keeps its
own markers, and only the text is translated.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

log = logging.getLogger(__name__)

_CITE_RUN_RE = re.compile(r"((?:\s*\[S\d+\])+)")
_CITE_RE = re.compile(r"\[(S\d+)\]")
_CJK_RE = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯＀-￯]")
_ARABIC_LETTER_RE = re.compile(r"[ء-ي]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
MOSTLY_ARABIC = 0.6

# English term -> Arabic, used in the local model's prompt and to replace English words left in its output.
MEDICAL_GLOSSARY: dict[str, str] = {
    "unless directed by a doctor": "ما لم يوصِ الطبيب بغير ذلك",
    "healthcare professional": "الطبيب",
    "healthcare provider": "الطبيب",
    "health care provider": "الطبيب",
    "doctor": "الطبيب",
    "pharmacist": "الصيدلي",
    "doses": "جرعات",
    "dose": "جرعة",
    "caplets": "أقراص",
    "caplet": "قرص",
    "tablets": "أقراص",
    "tablet": "قرص",
    "capsules": "كبسولات",
    "capsule": "كبسولة",
    "pregnancy": "الحمل",
    "adults": "البالغين",
    "children": "الأطفال",
    "medicine": "الدواء",
    "drug": "الدواء",
    "side effects": "الآثار الجانبية",
    "liver damage": "تلف الكبد",
}
# An English glossary word, possibly glued to an Arabic prefix by the model ("الdrug", "للadults").
_GLOSSARY_RE = re.compile(
    r"(?<![A-Za-z])(وال|بال|لل|ال|و|ب|ل)?(" + "|".join(re.escape(k) for k in sorted(MEDICAL_GLOSSARY, key=len, reverse=True))
    + r")(?![A-Za-z])", re.IGNORECASE
)
# "10 أطعمة" / "1 طعم": the model confuses the Arabic words for doses / tablets with "food" / "taste".
_FOOD_FOR_UNIT_RE = re.compile(r"(\d+|[٠-٩]+)(\s*)(أطعمة|اطعمة|الأطعمة|طعمات|طعم)(?![ء-ي])")
_ENGLISH_RUN_RE = re.compile(r"(?<![\w\[])(?:[A-Za-z][A-Za-z'\-]*[\s,;:]+){3,}[A-Za-z][A-Za-z'\-]*[.,;:]?")


class TranslationError(Exception):
    """The answer could not be translated (offline, rate limited, or the result was unusable)."""


class AnswerTranslator(Protocol):
    name: str

    def to_arabic(self, text: str) -> str:
        """Arabic version of a short English answer with its [S#] markers kept; raises TranslationError."""
        ...


# ----------------------------------------------------------------------------- shared helpers

@dataclass(frozen=True)
class Unit:
    text: str            # a sentence (or fragment) without citation markers
    markers: str = ""    # the markers that followed it, e.g. " [S1][S2]"


def split_cited(text: str) -> list[Unit]:
    """Split an answer into text pieces, each with the citation markers that follow it."""
    parts = _CITE_RUN_RE.split(text)
    units: list[Unit] = []
    for i in range(0, len(parts), 2):
        body = parts[i].strip()
        markers = parts[i + 1].strip() if i + 1 < len(parts) else ""
        lead = re.match(r"^[.,;:!?؟،؛]+", body)
        if lead and units:  # "fact [S1]. Next" -> the period closes the previous sentence, after its markers
            units[-1] = Unit(units[-1].text, units[-1].markers + lead.group(0))
            body = body[lead.end():].strip()
        if body or markers:
            units.append(Unit(body, (" " + markers) if markers else ""))
    return units


def join_cited(translated: Sequence[str], units: Sequence[Unit]) -> str:
    return " ".join((t.strip() + u.markers).strip() for t, u in zip(translated, units) if (t.strip() + u.markers).strip())


def is_mostly_arabic(text: str) -> bool:
    text = _CITE_RE.sub("", text)
    ar, lat = len(_ARABIC_LETTER_RE.findall(text)), len(_LATIN_LETTER_RE.findall(text))
    return ar > 0 and ar >= MOSTLY_ARABIC * (ar + lat)


def translate_units(text: str, translate_lines: Callable[[str], str]) -> str:
    """Translate the text of every unit in ONE call (one line per unit) and put each unit's markers back.

    If the translator merges or splits lines, the whole text is used and all markers are appended at the end.
    """
    units = split_cited(text)
    if not units:
        return text
    sources = [u.text for u in units]
    out = _CITE_RE.sub("", translate_lines("\n".join(s if s else "." for s in sources))).strip()
    lines = [ln for ln in out.split("\n") if ln.strip()]
    if len(lines) == len(units):
        return join_cited([ln if s else "" for ln, s in zip(lines, sources)], units)
    markers = "".join(f"[{m}]" for m in dict.fromkeys(_CITE_RE.findall(text)))
    return (" ".join(lines) + (" " + markers if markers else "")).strip()


def _glossary_term(match: re.Match[str]) -> str:
    """Arabic for an English glossary word, merging an Arabic prefix the model glued to it (للadults -> للبالغين)."""
    prefix, term = match.group(1) or "", MEDICAL_GLOSSARY[match.group(2).lower()]
    if not prefix:
        return term
    if prefix == "ال":
        return term if term.startswith("ال") else "ال" + term
    if term.startswith("ال"):
        if prefix in ("لل", "ل"):
            return "لل" + term[2:]          # ل + البالغين -> للبالغين
        if prefix in ("وال", "بال"):
            return prefix + term[2:]        # وال + الأطفال -> والأطفال
    return prefix + term                    # و / ب + الدواء -> والدواء / بالدواء


def sanitize_arabic_medical(arabic: str, english: str) -> str:
    """Repair known mistranslations and leftover English in a translated medical answer.

    * "10 أطعمة" / "1 طعم" -> tablets or doses, whichever the English answer was talking about.
    * English glossary terms left untranslated -> their Arabic equivalent.
    * Remaining runs of 4+ English words (boilerplate the model did not translate) are dropped; drug names, which
      are one to three words, are kept.
    """
    eng = english.lower()
    tablets = bool(re.search(r"\b(caplet|tablet|pill)s?\b", eng))
    doses = bool(re.search(r"\bdoses?\b", eng))

    def unit(match: re.Match[str]) -> str:
        n, space, word = match.group(1), match.group(2), match.group(3)
        plural = word not in ("طعم",)
        if tablets or not doses:
            return f"{n}{space}{'أقراص' if plural else 'قرص'}"
        return f"{n}{space}{'جرعات' if plural else 'جرعة'}"

    text = _FOOD_FOR_UNIT_RE.sub(unit, arabic)
    text = _GLOSSARY_RE.sub(_glossary_term, text)
    text = _ENGLISH_RUN_RE.sub("", text)
    text = re.sub(r"\s+([.,،؛:!؟])", r"\1", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


# ----------------------------------------------------------------------------- online: deep-translator backends

def _google_translate(text: str, source: str = "en", target: str = "ar") -> str:
    from deep_translator import GoogleTranslator  # imported lazily: optional, and only needed online

    return str(GoogleTranslator(source=source, target=target).translate(text) or "")


MYMEMORY_MAX_CHARS = 480  # MyMemory rejects requests over 500 characters


_MYMEMORY_CODES = {"en": "en-GB", "ar": "ar-SA"}


def _mymemory_translate(text: str, source: str = "en", target: str = "ar") -> str:
    """MyMemory, line batches of at most ~480 characters (one request each), lines kept in order."""
    from deep_translator import MyMemoryTranslator

    translator = MyMemoryTranslator(source=_MYMEMORY_CODES[source], target=_MYMEMORY_CODES[target])
    batches: list[list[str]] = [[]]
    for line in text.split("\n"):
        if batches[-1] and len("\n".join([*batches[-1], line])) > MYMEMORY_MAX_CHARS:
            batches.append([])
        batches[-1].append(line[:MYMEMORY_MAX_CHARS])
    out: list[str] = []
    for batch in batches:
        result = str(translator.translate("\n".join(batch)) or "")
        if "MYMEMORY WARNING" in result.upper():  # daily free quota used up: returned as "translated" text
            raise TranslationError("MyMemory daily quota reached")
        out.append(result)
    return "\n".join(out)


TranslateFn = Callable[[str, str, str], str]  # (text, source, target) with language codes "en" / "ar"


class OnlineAnswerTranslator:
    """A deep-translator backend with a hard timeout and a pause after failures (shared by both directions:
    a service that is blocked or offline is skipped for answers AND questions)."""

    def __init__(self, name: str, translate_fn: TranslateFn, timeout_s: float = 6.0,
                 cooldown_s: float = 300.0) -> None:
        self.name = name
        self.timeout_s = timeout_s
        self.cooldown_s = cooldown_s
        self._translate = translate_fn
        self._retry_at = 0.0

    def to_arabic(self, text: str) -> str:
        out = translate_units(text, lambda lines: self.translate(lines, "en", "ar"))
        if _CJK_RE.search(out) or not is_mostly_arabic(out):
            raise TranslationError(f"{self.name} did not return Arabic")
        return sanitize_arabic_medical(out, text)

    def translate(self, text: str, source: str, target: str) -> str:
        """Raw translation; raises TranslationError, and pauses this backend after a failure."""
        if time.monotonic() < self._retry_at:
            raise TranslationError(f"{self.name} paused after a recent failure")
        try:
            return self._call(text, source, target)
        except TranslationError:
            self._retry_at = time.monotonic() + self.cooldown_s
            raise

    def _call(self, text: str, source: str, target: str) -> str:
        """Run the blocking request in a daemon thread: deep-translator sets no timeout of its own."""
        box: dict[str, object] = {}

        def run() -> None:
            try:
                box["out"] = self._translate(text, source, target)
            except Exception as exc:  # network errors, HTTP 429 (TooManyRequests), quota, parsing errors
                box["err"] = exc

        worker = threading.Thread(target=run, name=f"{self.name}-translate", daemon=True)
        worker.start()
        worker.join(self.timeout_s)
        if worker.is_alive():
            raise TranslationError(f"{self.name} timed out after {self.timeout_s:.0f}s")
        if "err" in box:
            err = box["err"]
            raise TranslationError(f"{self.name} failed: {err.__class__.__name__}: {err}")
        out = str(box.get("out") or "")
        if not out.strip():
            raise TranslationError(f"{self.name} returned nothing")
        return out


class GoogleAnswerTranslator(OnlineAnswerTranslator):
    def __init__(self, timeout_s: float = 6.0, cooldown_s: float = 900.0,
                 translate_fn: TranslateFn = _google_translate) -> None:
        super().__init__("google", translate_fn, timeout_s, cooldown_s)


class MyMemoryAnswerTranslator(OnlineAnswerTranslator):
    def __init__(self, timeout_s: float = 10.0, cooldown_s: float = 300.0,
                 translate_fn: TranslateFn = _mymemory_translate) -> None:
        super().__init__("mymemory", translate_fn, timeout_s, cooldown_s)


# ----------------------------------------------------------------------------- offline: the local model

def local_translation_prompt() -> str:
    glossary = "\n".join(f"- {en} = {ar}" for en, ar in MEDICAL_GLOSSARY.items())
    return (
        "أنت مترجم طبي. ترجم كل سطر يرسله المستخدم من الإنجليزية إلى العربية الفصحى بدقة، سطرًا مقابل سطر وبنفس عدد "
        "الأسطر. أبقِ أسماء الأدوية والأرقام والوحدات (mg، مجم) كما هي. لا تضف معلومات ولا تحذف شيئًا. "
        "اكتب الترجمة العربية فقط.\n"
        "استخدم هذه المصطلحات دائمًا:\n" + glossary
    )


class TextGeneratingLLM(Protocol):
    def generate_text(self, system: str, text: str, max_tokens: int = 500) -> str: ...


class LocalAnswerTranslator:
    """Offline fallback: the local model with a medical glossary, then the medical sanitizer."""

    name = "local-llm"

    def __init__(self, llm: TextGeneratingLLM) -> None:
        self.llm = llm

    def to_arabic(self, text: str) -> str:
        system = local_translation_prompt()
        try:
            out = translate_units(text, lambda lines: self.llm.generate_text(
                system, lines, max_tokens=min(900, 80 + 3 * len(lines) // 2)))
        except Exception as exc:
            raise TranslationError(f"local translation failed: {exc}") from exc
        if _CJK_RE.search(out):
            raise TranslationError("local translation leaked other scripts")
        out = sanitize_arabic_medical(out, text)
        if not is_mostly_arabic(out):
            raise TranslationError("local translation did not return Arabic")
        return out


# ----------------------------------------------------------------------------- chain

class TranslatorChain:
    """Tries each translator in order; `last_used` names the one that succeeded (for logs and tests)."""

    def __init__(self, translators: Sequence[AnswerTranslator]) -> None:
        self.translators = list(translators)
        self.last_used: str | None = None
        self.name = " -> ".join(t.name for t in self.translators)

    def to_arabic(self, text: str) -> str:
        errors: list[str] = []
        for t in self.translators:
            t0 = time.perf_counter()
            try:
                out = t.to_arabic(text)
            except TranslationError as exc:
                errors.append(f"{t.name}: {exc}")
                log.info("translator %s unavailable (%s)", t.name, exc)
                continue
            self.last_used = t.name
            log.info("answer translated to Arabic by %s in %.2fs", t.name, time.perf_counter() - t0)
            return out
        self.last_used = None
        raise TranslationError("; ".join(errors) or "no translator configured")


# ----------------------------------------------------------------------------- questions: Arabic -> English

class QueryTranslator:
    """English version of a short Arabic question, for searching the English openFDA leaflets.

    Uses the same online backends (and their pauses) as the answer translation; '' when offline, in which case
    retrieval simply uses the Arabic question alone. Results are cached: demo questions repeat.
    """

    def __init__(self, backends: Sequence[OnlineAnswerTranslator], cache_size: int = 256) -> None:
        self.backends = list(backends)
        self.cache_size = cache_size
        self._cache: dict[str, str] = {}
        self.last_used: str | None = None

    def to_english(self, text: str) -> str:
        text = text.strip()
        if not text:
            return ""
        if text in self._cache:
            return self._cache[text]
        self.last_used = None
        for backend in self.backends:
            t0 = time.perf_counter()
            try:
                out = backend.translate(text, "ar", "en").strip()
            except TranslationError as exc:
                log.info("question translator %s unavailable (%s)", backend.name, exc)
                continue
            if out and not _ARABIC_LETTER_RE.search(out) and not _CJK_RE.search(out):
                log.info("question translated by %s in %.2fs: %r", backend.name, time.perf_counter() - t0, out)
                self.last_used = backend.name
                if len(self._cache) >= self.cache_size:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[text] = out
                return out
        return ""


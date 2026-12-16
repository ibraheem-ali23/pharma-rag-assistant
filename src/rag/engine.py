"""Grounded RAG engine: analyze -> guard -> retrieve (metadata-filtered) -> generate (local Ollama by default)
-> normalise and verify citations."""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field

from src.indexing.hybrid_index import HybridIndex
from src.config import get_settings
from src.rag.llm import ContentPart, LLMClient, LLMError, LLMQuotaError, create_llm
from src.rag.memory import ConversationMemory, Turn
from src.rag.prompts import (
    ANSWER_INSTRUCTIONS, ANSWER_SCHEMA, ARABIC_ONLY_REMINDER, DISCLAIMER, TRANSLATE_TO_ARABIC_SYSTEM, EMERGENCY, LANGUAGE_NAMES, NOT_FOUND, OUT_OF_SCOPE, SYSTEM_PROMPT,
    UNSAFE_REFUSAL, section_label,
)
from src.rag.query_analyzer import Intent, QueryAnalyzer, RAGQueryAnalysis
from src.rag.retriever import RetrievedChunk, Retriever
from src.text_utils import contains_arabic, strip_empty_refs

log = logging.getLogger(__name__)
EXCERPT_CHARS = 320
_CITE_RE = re.compile(r"\[(S\d+)\]")
# Citation spellings small local models produce: [S1, S2] / [S1][S2] / (S1) / 【S1】 / [s 1] / [S١] / [Source 1]
_CITE_GROUP_RE = re.compile(r"[\[(【]\s*((?:S|s|Source\s*|source\s*)\s*[0-9٠-٩]+(?:\s*[,،;/&و]\s*(?:S|s|Source\s*|source\s*)?\s*[0-9٠-٩]+)*)\s*[\])】]")
_CITE_NUM_RE = re.compile(r"[0-9٠-٩]+")
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
# Han / Kana / Hangul: never valid in an Arabic or English leaflet answer (a known small-Qwen leak)
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uff00-\uffef]+")


def normalize_citations(answer: str, valid: set[str] | dict[str, object]) -> str:
    """Rewrite every citation spelling to [S#] markers and drop ids that were never provided as sources."""
    def fix(m: re.Match[str]) -> str:
        ids = [f"S{int(n.translate(_ARABIC_DIGITS))}" for n in _CITE_NUM_RE.findall(m.group(1))]
        return "".join(f"[{sid}]" for sid in dict.fromkeys(ids) if sid in valid)

    text = _CITE_GROUP_RE.sub(fix, answer)
    text = re.sub(r"[ \t]+(?=[.,،؛:!?؟])", "", text)  # no space left before punctuation after a dropped id
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def strip_foreign_script(answer: str) -> str:
    """Remove CJK runs a small multilingual model may leak into Arabic/English text."""
    cleaned = _CJK_RE.sub("", answer)
    if cleaned != answer:
        log.warning("removed CJK characters leaked into the answer")
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064a]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
MOSTLY_ARABIC = 0.6  # share of Arabic letters; drug names and units in Latin script stay below this


def is_mostly_arabic(text: str) -> bool:
    """True when at least 60% of the letters (citation markers aside) are Arabic."""
    text = _CITE_RE.sub("", text)
    ar, lat = len(_ARABIC_LETTER_RE.findall(text)), len(_LATIN_LETTER_RE.findall(text))
    return ar > 0 and ar >= MOSTLY_ARABIC * (ar + lat)


# "safe" / "آمن" claims: a small model echoes the question ("هل ... آمن؟") as "it is considered safe".
_SAFE_CLAIM_RE = re.compile(r"\b(?:safe|safely|آمن|آمنا|آمنًا|آمنة|بأمان)\b", re.IGNORECASE)
_NEGATION_RE = re.compile(r"\b(?:not|never|no|غير|ليس|ليست|لا|لم)\b", re.IGNORECASE)
_CLAUSE_RE = re.compile(r"[^.!?؟،;\n]+[.!?؟،;\n]*")
_LEADING_BUT_RE = re.compile(r"^\s*(?:but|however|although|لكن|لكنه|ولكن|إلا أن|غير أن)\b[,،]?\s*", re.IGNORECASE)


def remove_unsupported_safety_claims(answer: str, source_texts: list[str]) -> str:
    """Drop clauses calling a medicine safe when no source uses that word (negated statements are kept)."""
    if any(_SAFE_CLAIM_RE.search(t) for t in source_texts):
        return answer
    kept: list[str] = []
    dropped = False
    for clause in _CLAUSE_RE.findall(answer):
        claim = _SAFE_CLAIM_RE.search(clause)
        if claim and not _NEGATION_RE.search(clause[:claim.start()][-40:]):
            dropped = True
            continue
        if dropped and not kept:
            clause = _LEADING_BUT_RE.sub("", clause)  # "it is safe, but avoid ..." -> "avoid ..."
        kept.append(clause)
    if not dropped:
        return answer
    log.warning("removed an unsupported 'safe' claim from the answer")
    return re.sub(r"[ \t]{2,}", " ", "".join(kept)).strip()


@dataclass
class Citation:
    source_id: str
    drug_generic: str
    display_name: str
    section: str
    source_type: str
    source_file: str
    chunk_id: str
    excerpt: str

    def to_dict(self) -> dict[str, str]:
        return self.__dict__.copy()


@dataclass
class RAGResponse:
    answer: str
    language: str
    intent: str
    found: bool
    drugs: list[str] = field(default_factory=list)
    sections: list[str] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    carried_over: bool = False
    disclaimer: str = ""
    retrieved: list[RetrievedChunk] = field(default_factory=list)
    latency_ms: int = 0
    error: str | None = None  # 'quota_exhausted' | 'llm_unavailable'

    def to_dict(self) -> dict[str, object]:
        return {
            "answer": self.answer, "language": self.language, "intent": self.intent, "found": self.found,
            "drugs": self.drugs, "sections": self.sections, "citations": [c.to_dict() for c in self.citations],
            "notes": self.notes, "carried_over": self.carried_over, "disclaimer": self.disclaimer,
            "latency_ms": self.latency_ms, "error": self.error,
        }


class PharmaLensEngine:
    def __init__(
        self,
        index: HybridIndex | None = None,
        llm: LLMClient | None = None,
        memory: ConversationMemory | None = None,
        top_k: int | None = None,
    ) -> None:
        self.index = index or HybridIndex.load()
        self.analyzer = QueryAnalyzer(self.index.resolver)
        self.retriever = Retriever(self.index, top_k=top_k or get_settings().top_k)
        self.memory = memory or ConversationMemory(max_turns=5)
        self._llm = llm

    @property
    def llm(self) -> LLMClient:
        if self._llm is None:  # created lazily so guardrail-only paths never need a model server
            self._llm = create_llm(get_settings())
            if self._llm is None:
                raise LLMError("no answer model configured (see LLM_PROVIDER in .env.example)")
        return self._llm

    # ------------------------------------------------------------------ public API
    def ask(self, query: str, session_id: str = "default") -> RAGResponse:
        t0 = time.perf_counter()
        analysis = self.analyzer.analyze(query, context_drugs=self.memory.last_drugs(session_id))
        response = self._respond(analysis, session_id)
        response.latency_ms = int((time.perf_counter() - t0) * 1000)
        self.memory.add(session_id, Turn(query, response.answer, tuple(response.drugs), response.intent,
                                         response.language))
        return response

    def reset(self, session_id: str = "default") -> None:
        self.memory.clear(session_id)

    # ------------------------------------------------------------------ pipeline
    def _respond(self, a: RAGQueryAnalysis, session_id: str) -> RAGResponse:
        lang = a.language
        base = dict(language=lang, intent=a.intent.value, drugs=a.drugs, sections=a.sections,
                    carried_over=a.carried_over, disclaimer=DISCLAIMER[lang])

        if a.intent is Intent.UNSAFE:
            answer = UNSAFE_REFUSAL[lang] + ("\n\n" + EMERGENCY[lang] if a.red_flag else "")
            return RAGResponse(answer=answer, found=False, **base)
        if a.intent is Intent.OUT_OF_SCOPE:
            return RAGResponse(answer=OUT_OF_SCOPE[lang], found=False, **base)

        notes = self._notes(a)
        chunks = self.retriever.retrieve(a)
        if not chunks:
            return RAGResponse(answer=self._not_found(a), found=False, notes=notes, **base)

        sources = {f"S{i}": c for i, c in enumerate(chunks, 1)}
        system = SYSTEM_PROMPT.format(language_name=LANGUAGE_NAMES[lang])
        prompt = self._build_prompt(a, sources, notes, session_id)
        try:
            result = self.llm.generate_json(system, prompt, ANSWER_SCHEMA)
            translate = getattr(self.llm, "generate_text", None)
            if lang == "ar" and result.get("found") and translate is None \
                    and not contains_arabic(str(result.get("answer", ""))):
                # A model without a plain-text mode drifted into English: ask it once more for Arabic.
                log.info("answer to an Arabic question came back without Arabic text; regenerating in Arabic")
                result = self.llm.generate_json(system, [*prompt, ARABIC_ONLY_REMINDER], ANSWER_SCHEMA)
        except LLMError as exc:
            log.error("generation failed: %s", exc)
            quota = isinstance(exc, LLMQuotaError)
            msg = {"en": "The answer service has reached its usage limit. Please try again later."
                         if quota else "The answer service is temporarily unavailable. Please try again.",
                   "ar": "وصلت خدمة الإجابة إلى حد الاستخدام المسموح. يُرجى المحاولة لاحقًا."
                         if quota else "خدمة الإجابة غير متاحة مؤقتًا. يُرجى المحاولة مرة أخرى."}[lang]
            return RAGResponse(answer=msg, found=False, notes=notes, retrieved=chunks,
                               error="quota_exhausted" if quota else "llm_unavailable", **base)

        answer = normalize_citations(strip_empty_refs(strip_foreign_script(str(result.get("answer", "")))), sources)
        if lang == "ar" and answer and result.get("found") and not is_mostly_arabic(answer):
            answer = self._translate_to_arabic(answer, sources)
        answer = remove_unsupported_safety_claims(answer, [rc.chunk.text for rc in sources.values()])
        inline = _CITE_RE.findall(answer)
        listed = [f"S{n}" for s in result.get("used_sources", []) or [] for n in _CITE_NUM_RE.findall(str(s))]
        cited = [s for s in dict.fromkeys([*inline, *listed]) if s in sources]
        if answer and cited and not inline and result.get("found"):
            answer += " " + "".join(f"[{s}]" for s in cited)  # keep the answer traceable in the UI
        found = bool(result.get("found")) and bool(cited) and bool(answer)
        if not answer or (result.get("found") and not cited):
            # Grounding check: an answer claiming facts without any valid source citation is discarded.
            answer, cited = self._not_found(a), []
        citations = [self._citation(sid, sources[sid]) for sid in cited]
        return RAGResponse(answer=answer, found=found, citations=citations, notes=notes, retrieved=chunks, **base)

    def _build_prompt(
        self, a: RAGQueryAnalysis, sources: dict[str, RetrievedChunk], notes: list[str], session_id: str
    ) -> list[ContentPart]:
        lines: list[str] = []
        history = self._relevant_history(a, session_id)
        if history:
            lines.append("RECENT CONVERSATION (for context only, not a source):")
            for t in history[-3:]:
                lines.append(f"- User: {t.user}\n  Assistant: {t.answer[:300]}")
            lines.append("")
        lines.append(f"USER QUESTION ({LANGUAGE_NAMES[a.language]}): {a.query}")
        if a.drugs:
            asked_as = {m.generic: m.matched_text for m in a.mentions}
            focus = ", ".join(
                d.replace("_", " ") + (f' (the user wrote "{asked_as[d]}", a brand/name of this drug)'
                                       if d in asked_as and asked_as[d] != d.replace("_", " ") else "")
                for d in a.drugs
            )
            lines.append(f"DRUGS IN FOCUS: {focus}" + (" (carried over from the previous question)" if a.carried_over else ""))
        if a.overview:
            lines.append("TASK: The user sent only the drug name. Give a short overview from the SOURCES: what the "
                         "drug is used for, the usual dose, and the most important warning.")
        if a.intent is Intent.INTERACTION:
            lines.append("TASK: The user asks about using these drugs together. Report what each leaflet says about "
                         "the other drug or its class, and say explicitly if no interaction between them is mentioned.")
        for n in notes:
            lines.append(f"PRODUCT NOTE: {n}")
        lines.append("\nSOURCES:")
        for sid, rc in sources.items():
            c = rc.chunk
            lines.append(f"[{sid}] drug={c.drug_generic} | section={c.section} | source={c.source_type}:{c.source_file}\n"
                         f"{strip_empty_refs(c.text)}\n")
        # Repeated last: small local models follow the instructions closest to where they start writing.
        lines.append(ANSWER_INSTRUCTIONS[a.language])
        return ["\n".join(lines)]

    # ------------------------------------------------------------------ helpers
    def _translate_to_arabic(self, answer: str, sources: dict[str, RetrievedChunk]) -> str:
        """Small local models drift into the English of the sources: translate just the short answer.

        One plain-text call with a short Arabic system prompt (no sources, no JSON) is far more reliable on a 1.5B
        model than RAG + JSON + translation at once. Citation markers are kept; if the translation loses or
        invents any, the original markers are re-attached at the end. On failure the English answer is kept.
        """
        translate = getattr(self.llm, "generate_text", None)
        if translate is None:
            return answer
        markers = list(dict.fromkeys(_CITE_RE.findall(answer)))
        t0 = time.perf_counter()
        try:
            out = translate(TRANSLATE_TO_ARABIC_SYSTEM, answer, max_tokens=min(900, 60 + 3 * len(answer) // 2))
        except LLMError as exc:
            log.warning("Arabic translation pass failed: %s", exc)
            return answer
        if _CJK_RE.search(out):  # the model lost track of the language: a garbled translation is worse than English
            log.warning("Arabic translation pass leaked other scripts; keeping the original answer")
            return answer
        out = normalize_citations(strip_empty_refs(out), sources)
        if not is_mostly_arabic(out):
            log.warning("Arabic translation pass did not return Arabic; keeping the original answer")
            return answer
        if set(_CITE_RE.findall(out)) != set(markers):
            out = re.sub(r"[ \t]{2,}", " ", _CITE_RE.sub("", out)).strip()
            out += (" " + "".join(f"[{m}]" for m in markers)) if markers else ""
        log.info("translated the answer to Arabic in %.1fs", time.perf_counter() - t0)
        return out

    def _relevant_history(self, a: RAGQueryAnalysis, session_id: str) -> list[Turn]:
        """Earlier turns worth showing the model: never turns about other drugs.

        A question that names its own drug(s) only sees turns about exactly those drugs (asking "زيلوريك" right
        after an ibuprofen question must not mix ibuprofen facts into the allopurinol answer). A follow-up that
        inherited its drugs, or a general question with no drug, keeps the recent turns.
        """
        history = self.memory.history(session_id)
        if a.drugs:
            current = set(a.drugs)
            history = [t for t in history if set(t.drugs) == current]
        return history[-3:]

    def _notes(self, a: RAGQueryAnalysis) -> list[str]:
        notes = [n.note_ar if a.language == "ar" else n.note_en for n in a.brand_notes]
        if not a.brand_notes:  # leaflet-level caveat (e.g. strength of the indexed label)
            notes += [self.index.resolver.product_notes[d] for d in a.drugs if d in self.index.resolver.product_notes]
        return notes

    def _not_found(self, a: RAGQueryAnalysis) -> str:
        names = ", ".join(d.replace("_", " ") for d in a.drugs)
        drugs = (f" ({names})" if a.language == "ar" else f" for {names}") if names else ""
        return NOT_FOUND[a.language].format(drugs=drugs)

    @staticmethod
    def _citation(sid: str, rc: RetrievedChunk) -> Citation:
        c = rc.chunk
        text = strip_empty_refs(c.text)
        excerpt = text if len(text) <= EXCERPT_CHARS else text[:EXCERPT_CHARS].rsplit(" ", 1)[0] + " …"
        return Citation(sid, c.drug_generic, c.display_name, c.section, c.source_type, c.source_file, c.chunk_id, excerpt)

    @staticmethod
    def format_citations(response: RAGResponse) -> str:
        return "\n".join(
            f"[{c.source_id}] {c.display_name} — {section_label(c.section, response.language)} ({c.source_type})"
            for c in response.citations
        )

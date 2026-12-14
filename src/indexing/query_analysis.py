"""Bilingual query understanding: drug detection, section intent, retrieval query expansion."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from src.brands import BrandResolver, DrugMention
from src.indexing.sections import SECTION_EXPANSION_EN, SECTION_KEYWORDS
from src.text_utils import contains_arabic, normalize_for_match

Language = Literal["ar", "en", "mixed"]
_AR_PREFIXES = ("وال", "بال", "لل", "ال", "و", "ب", "ل", "ف")


@dataclass
class QueryAnalysis:
    query: str
    language: Language
    mentions: list[DrugMention] = field(default_factory=list)
    sections: list[str] = field(default_factory=list)
    dense_query: str = ""
    sparse_query: str = ""

    @property
    def drugs(self) -> list[str]:
        return [m.generic for m in self.mentions]


def detect_language(text: str) -> Language:
    has_ar = contains_arabic(text)
    has_en = any("a" <= c.lower() <= "z" for c in text)
    return "mixed" if has_ar and has_en else ("ar" if has_ar else "en")


def _token_variants(token: str) -> set[str]:
    out = {token}
    for p in _AR_PREFIXES:
        if token.startswith(p) and len(token) - len(p) >= 2:
            out.add(token[len(p):])
    return out


def detect_sections(query: str) -> list[str]:
    norm = normalize_for_match(query)
    padded = f" {norm} "
    variants = [_token_variants(t) for t in norm.split()]
    hits: list[str] = []
    for section, keywords in SECTION_KEYWORDS.items():
        for kw in keywords:
            kw_n = normalize_for_match(kw)
            if " " in kw_n:
                matched = f" {kw_n} " in padded or kw_n in norm
            elif contains_arabic(kw_n):
                # substring within any prefix-stripped token: "حفظ" matches "احفظ", "يحفظ", "بالحفظ"
                matched = any(kw_n in x for v in variants for x in v)
            else:
                matched = any(tok.startswith(kw_n) for tok in norm.split())
            if matched:
                hits.append(section)
                break
    return hits


def analyze_query(query: str, resolver: BrandResolver) -> QueryAnalysis:
    mentions = resolver.detect(query)
    sections = detect_sections(query)
    if len(mentions) >= 2 and "drug_interactions" not in sections:
        sections.append("drug_interactions")

    drug_terms = " ".join(m.generic.replace("_", " ") for m in mentions)
    section_terms = " ".join(SECTION_EXPANSION_EN[s] for s in sections)
    lang = detect_language(query)
    dense = query if not (drug_terms or section_terms) else f"{query} | {drug_terms} {section_terms}".strip()
    sparse = f"{query} {drug_terms} {section_terms}".strip()
    return QueryAnalysis(query=query, language=lang, mentions=mentions, sections=sections,
                         dense_query=dense, sparse_query=sparse)

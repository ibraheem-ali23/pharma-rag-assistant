"""Metadata-filtered hybrid retrieval with lightweight reranking.

* Drugs detected  -> retrieval is hard-filtered to those drugs' chunks (no cross-drug leakage).
* Interaction     -> retrieve per drug, prioritising drug_interactions / warnings, and boost chunks
                     that mention the *other* drug (by name, brand or pharmacological class).
* No drug         -> global hybrid search.
Reranking = RRF (dense + BM25) x section-intent boost x cross-mention boost. A neural cross-encoder
was deliberately not used: on CPU it would add seconds per query for little gain over this scheme.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

from src.config import LEAFLETS_DIR
from src.indexing.hybrid_index import CANDIDATES, HybridIndex, SearchResult
from src.models import Chunk
from src.rag.context import expand_query
from src.rag.query_analyzer import Intent, RAGQueryAnalysis
from src.text_utils import normalize_for_match

INTERACTION_SECTIONS = ("drug_interactions", "warnings_and_precautions")
CROSS_MENTION_BOOST = 1.6
PRIMARY_SECTION_BOOST = 1.25  # extra weight for the first interaction section
# Leaflet sections open with their summary ("Risk Summary: avoid use from 30 weeks ..."); with only 3 chunks for a
# local model, that opening chunk must not lose to detail chunks such as animal studies.
LEAD_CHUNK_BOOST = 1.6
# A question naming an uploaded leaflet's own brand ("تركافيكس") is answered from that leaflet first; openFDA
# chunks of the same active ingredient only fill the remaining places.
UPLOAD_PRIORITY = 20.0
MAX_PER_SECTION = 2  # keep the few chunks a local model gets diverse: at most 2 from any one section

# Pharmacological class terms a leaflet may use instead of the other drug's name.
CLASS_TERMS: dict[str, tuple[str, ...]] = {
    "analgesic_nsaid": ("nsaid", "nonsteroidal anti-inflammatory", "anti-inflammatory"),
    "analgesic": ("analgesic",),
    "analgesic_opioid": ("opioid",),
    "antibiotic": ("antibiotic", "antibacterial"),
    "cardiovascular": ("antihypertensive", "beta-blocker", "beta-adrenergic", "blood pressure"),
    "cardiovascular_lipid": ("statin", "hmg-coa"),
    "cardiovascular_diuretic": ("diuretic", "thiazide"),
    "cardiovascular_antiplatelet": ("antiplatelet", "platelet"),
    "cardiovascular_anticoagulant": ("anticoagulant", "warfarin", "bleeding"),
    "diabetes": ("antidiabetic", "hypoglycemic", "hypoglycemia", "blood glucose", "insulin"),
    "diabetes_insulin": ("insulin", "hypoglycemia", "antidiabetic", "blood glucose"),
    "gastrointestinal": ("proton pump", "antacid", "gastric"),
    "allergy": ("antihistamine",),
    "respiratory": ("bronchodilator", "beta-agonist", "corticosteroid"),
    "corticosteroid": ("corticosteroid", "steroid"),
}


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    dense_rank: int | None
    sparse_rank: int | None

    def to_dict(self) -> dict[str, object]:
        return {**self.chunk.metadata(), "chunk_id": self.chunk.chunk_id, "score": round(self.score, 5),
                "dense_rank": self.dense_rank, "sparse_rank": self.sparse_rank, "text": self.chunk.text}


def search_queries(analysis: RAGQueryAnalysis) -> tuple[list[str], str]:
    """Dense queries and the BM25 query. An Arabic question with an English translation is searched both ways:
    the English text matches the English openFDA leaflets, the Arabic text matches Arabic uploaded leaflets."""
    extra = expand_query(analysis.query_en or analysis.query)  # e.g. empty stomach -> food meal milk
    if not analysis.query_en:
        return [analysis.dense_query], f"{analysis.sparse_query} {extra}".strip()
    focus = analysis.dense_query.partition(" | ")[2]  # drug and section terms the analyzer added
    english = f"{analysis.query_en} {extra} | {focus}".strip(" |")
    return [english, analysis.dense_query], f"{analysis.sparse_query} {analysis.query_en} {extra}".strip()


def diverse(results: list[RetrievedChunk], k: int, per_section: int = MAX_PER_SECTION) -> list[RetrievedChunk]:
    """Best-first selection of k chunks with at most `per_section` from any one section (topped up if short)."""
    picked: list[RetrievedChunk] = []
    counts: dict[str, int] = {}
    for r in results:
        if len(picked) < k and counts.get(r.chunk.section, 0) < per_section:
            picked.append(r)
            counts[r.chunk.section] = counts.get(r.chunk.section, 0) + 1
    for r in results:  # a drug with few sections: fill the remaining places in rank order
        if len(picked) >= k:
            break
        if r not in picked:
            picked.append(r)
    return sorted(picked, key=results.index)


def upload_prefixes(upload_ids: list[str]) -> tuple[str, ...]:
    """Chunk-id prefixes of the given uploads (the uploader indexes them as "upload:<id>::...")."""
    return tuple(f"upload:{u}::" for u in upload_ids)


def _load_categories() -> dict[str, str]:
    cats: dict[str, str] = {}
    for p in LEAFLETS_DIR.glob("*.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        cats[data["drug_generic"]] = data.get("category", "")
    return cats


class Retriever:
    def __init__(self, index: HybridIndex, top_k: int = 8) -> None:
        self.index = index
        self.top_k = top_k
        self.categories = _load_categories()

    def retrieve(self, analysis: RAGQueryAnalysis, top_k: int | None = None) -> list[RetrievedChunk]:
        k = top_k or self.top_k
        if analysis.intent in (Intent.UNSAFE, Intent.OUT_OF_SCOPE):
            return []
        drugs = [d for d in analysis.drugs if d in self.index.drugs()]
        if not drugs:
            if analysis.drugs:  # drug recognised but nothing indexed for it -> nothing to ground on
                return []
            hits = self.index.search_with(*search_queries(analysis), top_k=k, sections=analysis.sections)
            return [self._wrap(h) for h in hits]
        if analysis.intent is Intent.INTERACTION and len(drugs) >= 2:
            return self._interaction(analysis, drugs, k)
        if analysis.overview and len(drugs) == 1:
            return self._overview(analysis, drugs[0], k)
        if len(drugs) == 1:
            targeted = set(analysis.sections)
            prefixes = upload_prefixes(analysis.upload_ids)

            def boost(chunk: Chunk) -> float:
                b = LEAD_CHUNK_BOOST if chunk.section in targeted and chunk.chunk_id.endswith("::000") else 1.0
                return b * (UPLOAD_PRIORITY if prefixes and chunk.chunk_id.startswith(prefixes) else 1.0)

            # With an uploaded leaflet in play, rank every chunk of the drug so none of the upload's is left out.
            pool = sum(1 for c in self.index.chunks.values() if c.drug_generic == drugs[0]) if prefixes else 0
            # All sections of the drug are searched; a guessed section is only a soft boost. More hits than
            # needed are ranked so the final few can be spread over different sections.
            hits = self.index.search_with(*search_queries(analysis), top_k=k * 3, drugs=drugs,
                                          sections=analysis.sections, extra_boost=boost,
                                          candidates=max(CANDIDATES, pool))
            return diverse([self._wrap(h) for h in hits], k)
        return self._per_drug(analysis, drugs, k, analysis.sections)

    # ------------------------------------------------------------------ strategies
    def _overview(self, analysis: RAGQueryAnalysis, drug: str, k: int) -> list[RetrievedChunk]:
        """Bare drug name: the opening chunk of indications, then dosage, then warnings (in leaflet order)."""
        out: list[RetrievedChunk] = []
        prefixes = upload_prefixes(analysis.upload_ids)
        for section in analysis.sections:
            pool = [c for c in self.index.chunks.values() if c.drug_generic == drug and c.section == section]
            preferred = [c for c in pool if prefixes and c.chunk_id.startswith(prefixes)]  # the named upload first
            first = min(preferred or pool, key=lambda c: c.chunk_id, default=None)
            if first is not None:
                out.append(RetrievedChunk(first, 1.0 / (len(out) + 1), None, None))
        if len(out) < k:  # a leaflet missing some of these sections: fill up with the best general matches
            seen = {r.chunk.chunk_id for r in out}

            def boost(chunk: Chunk) -> float:
                return UPLOAD_PRIORITY if prefixes and chunk.chunk_id.startswith(prefixes) else 1.0

            hits = self.index.search_with(*search_queries(analysis), top_k=k, drugs=[drug],
                                          sections=analysis.sections, extra_boost=boost)
            out += [self._wrap(h) for h in hits if h.chunk.chunk_id not in seen]
        return out[:k]

    def _per_drug(self, analysis: RAGQueryAnalysis, drugs: list[str], k: int, sections: list[str]) -> list[RetrievedChunk]:
        """Equal share per drug so every mentioned drug is represented; each search is filtered to ONE drug."""
        each = max(2, math.ceil(k / len(drugs)))
        out: list[RetrievedChunk] = []
        for d in drugs:
            name = d.replace("_", " ")
            question = f"{analysis.query_en} {analysis.query}".strip()
            hits = self.index.search_with([f"{analysis.query_en} | {name}" if analysis.query_en else "",
                                           f"{analysis.query} | {name}"], f"{question} {name}",
                                          top_k=each, drugs=[d], sections=sections)
            out += [self._wrap(h) for h in hits]
        return self._interleave(out, drugs)

    def _interaction(self, analysis: RAGQueryAnalysis, drugs: list[str], k: int) -> list[RetrievedChunk]:
        each = max(2, math.ceil(k / len(drugs)))
        out: list[RetrievedChunk] = []
        for d in drugs:
            others = [o for o in drugs if o != d]
            terms = self._mention_terms(others)
            other_names = " ".join(o.replace("_", " ") for o in others)
            name = d.replace("_", " ")

            def boost(chunk: Chunk, terms: tuple[str, ...] = terms) -> float:
                b = PRIMARY_SECTION_BOOST if chunk.section == INTERACTION_SECTIONS[0] else 1.0
                text = normalize_for_match(chunk.text)
                return b * (CROSS_MENTION_BOOST if any(t in text for t in terms) else 1.0)

            hits = self.index.search_with(
                dense_query=f"{name} drug interactions with {other_names} concomitant use",
                sparse_query=f"{analysis.query} {analysis.query_en} {name} {other_names} drug interactions "
                             f"concomitant coadministration "
                             f"{' '.join(terms)}",
                top_k=each, drugs=[d], sections=list(INTERACTION_SECTIONS), extra_boost=boost,
            )
            out += [self._wrap(h) for h in hits]
        return self._interleave(out, drugs)

    # ------------------------------------------------------------------ helpers
    def leaflets_mention_each_other(self, drugs: list[str]) -> bool:
        """True if any chunk of one drug names another drug of the list (generic, brand or drug class)."""
        for d in drugs:
            terms = self._mention_terms([o for o in drugs if o != d])
            if any(c.drug_generic == d and any(t in normalize_for_match(c.text) for t in terms)
                   for c in self.index.chunks.values()):
                return True
        return False

    def _mention_terms(self, drugs: list[str]) -> tuple[str, ...]:
        terms: list[str] = []
        for d in drugs:
            terms.append(d.replace("_", " "))
            terms += [b for b in self.index.resolver.brands_for(d) if b.isascii()]
            terms += CLASS_TERMS.get(self.categories.get(d, ""), ())
        return tuple(dict.fromkeys(normalize_for_match(t) for t in terms if len(t) >= 4))

    @staticmethod
    def _interleave(results: list[RetrievedChunk], drugs: list[str]) -> list[RetrievedChunk]:
        """Round-robin by drug (each drug's list already best-first) so no drug is crowded out."""
        buckets = {d: sorted((r for r in results if r.chunk.drug_generic == d), key=lambda r: -r.score) for d in drugs}
        merged: list[RetrievedChunk] = []
        while any(buckets.values()):
            for d in drugs:
                if buckets[d]:
                    merged.append(buckets[d].pop(0))
        return merged

    @staticmethod
    def _wrap(h: SearchResult) -> RetrievedChunk:
        return RetrievedChunk(h.chunk, h.score, h.dense_rank, h.sparse_rank)

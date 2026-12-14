"""Long-lived backend services, built once at startup and shared by every request."""
from __future__ import annotations

import logging
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from backend.schemas import DrugInfo
from src.config import Settings, get_settings
from src.indexing.hybrid_index import HybridIndex
from src.ingestion.uploader import LeafletUploader
from src.rag.engine import PharmaLensEngine
from src.rag.llm import GeminiClient, LLMClient
from src.text_utils import contains_arabic, normalize_for_match
from src.voice.audio_handler import SpeechToText, TextToSpeech

log = logging.getLogger(__name__)


@dataclass
class Services:
    engine: PharmaLensEngine
    uploader: LeafletUploader
    stt: SpeechToText
    tts: TextToSpeech
    settings: Settings
    llm: LLMClient | None = None
    upload_lock: threading.Lock = field(default_factory=threading.Lock)  # index appends are serialized

    @property
    def index(self) -> HybridIndex:
        return self.engine.index

    @property
    def model_name(self) -> str:
        return self.llm.model if self.llm is not None else self.settings.gemini_model

    # ------------------------------------------------------------------ knowledge-base catalog
    def drug_catalog(self, query: str | None = None) -> list[DrugInfo]:
        """One entry per indexed generic, optionally filtered by a (brand/generic, Arabic/English) search term."""
        index, resolver = self.index, self.index.resolver
        chunks_per_drug: Counter[str] = Counter()
        sources: dict[str, set[str]] = defaultdict(set)
        display: dict[str, str] = {}
        for c in list(index.chunks.values()):
            chunks_per_drug[c.drug_generic] += 1
            sources[c.drug_generic].add(c.source_type)
            if c.source_type == "openFDA" or c.drug_generic not in display:
                display[c.drug_generic] = c.display_name

        wanted: set[str] | None = None
        if query and (q := normalize_for_match(query)):
            resolved = resolver.resolve(query)
            wanted = {
                g for g in chunks_per_drug
                if g == resolved or any(q in normalize_for_match(n)
                                        for n in (g, display[g], *resolver.brands_for(g)))
            }

        drugs: list[DrugInfo] = []
        for g in sorted(chunks_per_drug, key=lambda d: display[d].casefold()):
            if wanted is not None and g not in wanted:
                continue
            brands = resolver.brands_for(g)
            drugs.append(DrugInfo(
                drug_generic=g,
                display_name=display[g],
                brand_names_en=[b for b in brands if not contains_arabic(b)],
                brand_names_ar=[b for b in brands if contains_arabic(b)],
                source_type="openFDA" if "openFDA" in sources[g] else "user_upload",
                has_uploads="user_upload" in sources[g],
                chunks=chunks_per_drug[g],
            ))
        return drugs


def build_services(settings: Settings | None = None) -> Services:
    """Load the persisted hybrid index (Chroma + BM25) and wire the RAG, upload and voice services."""
    settings = settings or get_settings()
    if not HybridIndex.exists():
        raise RuntimeError("Index not found in data/index — run scripts/build_index.py first.")
    index = HybridIndex.load()
    llm: LLMClient | None = GeminiClient() if settings.gemini_api_key else None
    if llm is None:
        log.warning("GEMINI_API_KEY is not set: guardrails and search work, answers/voice/OCR will be unavailable")
    engine = PharmaLensEngine(index=index, llm=llm)
    return Services(
        engine=engine,
        uploader=LeafletUploader(index, llm=llm),
        stt=SpeechToText(lambda: engine.llm),
        tts=TextToSpeech(),
        settings=settings,
        llm=llm,
    )

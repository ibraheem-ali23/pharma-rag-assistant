"""Long-lived backend services, built once at startup and shared by every request."""
from __future__ import annotations

import logging
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from backend.schemas import DrugInfo
from src.config import Settings, get_settings
from src.indexing.hybrid_index import HybridIndex
from src.ingestion.uploader import LeafletUploader, OcrEngine
from src.ingestion.windows_ocr import default_ocr
from src.rag.engine import PharmaLensEngine
from src.rag.llm import LLMClient, LLMError, create_llm, describe_llm
from src.rag.translation import (
    AnswerTranslator, GoogleAnswerTranslator, LocalAnswerTranslator, MyMemoryAnswerTranslator,
    OnlineAnswerTranslator, QueryTranslator, TranslatorChain,
)
from src.text_utils import contains_arabic, normalize_for_match
from src.voice.audio_handler import GeminiTranscriber, SpeechToText, TextToSpeech, Transcriber
from src.voice.sapi_tts import default_offline_synth
from src.voice.whisper_stt import WhisperTranscriber

log = logging.getLogger(__name__)


@dataclass
class Services:
    engine: PharmaLensEngine
    uploader: LeafletUploader
    stt: SpeechToText
    tts: TextToSpeech
    settings: Settings
    llm: LLMClient | None = None
    ocr: OcrEngine | None = None
    upload_lock: threading.Lock = field(default_factory=threading.Lock)  # index appends are serialized

    @property
    def index(self) -> HybridIndex:
        return self.engine.index

    @property
    def model_name(self) -> str:
        if self.llm is not None:
            return self.llm.model
        return {"llamacpp": self.settings.llama_model_name, "ollama": self.settings.ollama_model,
                "gemini": self.settings.gemini_model}[self.settings.llm_provider]

    @property
    def model_label(self) -> str:
        """e.g. 'Local: qwen2.5:3b (Ollama)' for the status badge."""
        return describe_llm(self.llm, self.settings)

    @property
    def ocr_engine(self) -> str | None:
        """Who reads leaflet photos / scans: local Windows OCR, else the cloud model if it reads images."""
        if self.ocr is not None:
            return str(getattr(self.ocr, "label", None) or self.ocr.name)
        if getattr(self.llm, "accepts_images", False):
            return f"{self.model_name} (cloud vision)"
        return None

    @property
    def stt_engine(self) -> str:
        return str(getattr(self.stt.transcriber, "label", None) or self.stt.transcriber.name)

    def llm_reachable(self) -> bool | None:
        """True/False for a local server (cheap ping), None when not applicable (cloud or no model)."""
        ping = getattr(self.llm, "is_running", None)
        return bool(ping()) if callable(ping) else None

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


def build_translators(settings: Settings, llm: LLMClient | None) -> tuple[TranslatorChain | None,
                                                                         QueryTranslator | None]:
    """Answer translator (Arabic answers of a local model) and question translator (cross-lingual search).

    Both use the same online backends, so one that is blocked or offline is paused for both directions.
    ANSWER_TRANSLATOR=local keeps both steps offline (Arabic questions are then searched as written).
    """
    online: list[OnlineAnswerTranslator] = []
    if settings.answer_translator == "online":
        online = [GoogleAnswerTranslator(), MyMemoryAnswerTranslator()]
    questions = QueryTranslator(online) if online else None
    if not settings.is_local or settings.answer_translator == "off" or not hasattr(llm, "generate_text"):
        return None, questions
    chain: list[AnswerTranslator] = [*online, LocalAnswerTranslator(llm)]  # type: ignore[list-item]
    return TranslatorChain(chain), questions


def build_transcriber(settings: Settings, llm_provider: object) -> Transcriber:
    if settings.stt_provider == "gemini":
        return GeminiTranscriber(llm_provider)  # type: ignore[arg-type]
    return WhisperTranscriber(settings.whisper_model, compute_type=settings.whisper_compute_type,
                              beam_size=settings.whisper_beam_size)


def warm_up(services: Services) -> None:
    """Load the local models in the background so the first question / recording is not a cold start."""
    def run() -> None:
        warm = getattr(services.llm, "warm_up", None)
        if callable(warm):
            try:
                log.info("warmed up %s in %.1fs", services.model_label, warm())
            except LLMError as exc:
                log.warning("could not warm up the answer model: %s", exc)
        load = getattr(services.stt.transcriber, "load", None)
        if callable(load):
            try:
                load()
            except Exception as exc:  # e.g. first-time model download while offline
                log.warning("could not preload the speech model: %s", exc)

    threading.Thread(target=run, name="warm-up", daemon=True).start()


def build_services(settings: Settings | None = None, warm: bool = True) -> Services:
    """Load the persisted hybrid index (Chroma + BM25) and wire the RAG, upload and voice services."""
    settings = settings or get_settings()
    if not HybridIndex.exists():
        raise RuntimeError("Index not found in data/index — run scripts/build_index.py first.")
    index = HybridIndex.load()
    llm = create_llm(settings)
    if llm is None:
        log.warning("No answer model configured: guardrails and search work, answers/OCR will be unavailable")
    answers, questions = build_translators(settings, llm)
    engine = PharmaLensEngine(index=index, llm=llm, translator=answers, query_translator=questions)
    ocr = default_ocr()
    services = Services(
        engine=engine,
        uploader=LeafletUploader(index, llm=llm, ocr=ocr),
        stt=SpeechToText(build_transcriber(settings, lambda: engine.llm)),
        tts=TextToSpeech(offline=default_offline_synth()),
        settings=settings,
        llm=llm,
        ocr=ocr,
    )
    log.info("answers: %s | OCR: %s | speech-to-text: %s | offline TTS: %s", services.model_label,
             services.ocr_engine, services.stt_engine, "on" if services.tts.offline is not None else "off")
    if warm:
        warm_up(services)
    return services

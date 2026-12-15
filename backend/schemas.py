"""Typed request/response models of the PharmaLens HTTP API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.models import SourceType


class ErrorResponse(BaseModel):
    """Every non-2xx response: a stable machine code plus friendly English and Arabic messages."""

    error: str = Field(description="quota_exhausted | llm_unavailable | bad_audio | bad_upload | "
                                   "unsupported_media_type | tts_unavailable | internal_error")
    message: str
    message_ar: str
    transcript: str | None = Field(default=None, description="voice-chat only: what was heard before the failure, "
                                                             "so the question can be retried as text")


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    drugs_indexed: int
    total_chunks: int
    provider: Literal["llamacpp", "ollama", "gemini"] = Field(
        description="llamacpp (default) / ollama = local model on this machine; gemini = optional cloud")
    model: str = Field(description="model currently answering (Gemini: the fallback once the primary is exhausted)")
    model_label: str = Field(description="display label, e.g. 'Local: Qwen2.5-1.5B-Instruct-Q4_K_M (llama.cpp)'")
    ocr_engine: str | None = Field(default=None, description="reads scanned / photographed leaflets, e.g. "
                                                             "'Windows OCR (ar-SA, en-US)'")
    fallback_model: str | None = None
    llm_configured: bool
    llm_reachable: bool | None = Field(default=None, description="local server answering (None for cloud)")
    stt_engine: str = Field(description="speech-to-text engine, e.g. 'faster-whisper small (int8)'")
    offline_tts: bool = Field(default=False, description="an offline voice is available if the internet drops")
    embedding_model: str
    source_types: dict[str, int] = Field(default_factory=dict, description="chunk count per source type")


class DrugInfo(BaseModel):
    drug_generic: str
    display_name: str
    brand_names_en: list[str] = Field(default_factory=list)
    brand_names_ar: list[str] = Field(default_factory=list)
    source_type: SourceType = Field(description="openFDA, or user_upload for drugs known only from uploads")
    has_uploads: bool = False
    chunks: int


class DrugsResponse(BaseModel):
    count: int
    total: int
    drugs: list[DrugInfo]


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(default="default", min_length=1, max_length=128)
    include_audio: bool = False


class TTSRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    text: str = Field(min_length=1, max_length=6000)
    language: Literal["ar", "en"] | None = Field(default=None, description="detected from the text when omitted")


class CitationOut(BaseModel):
    source_id: str
    drug_generic: str
    display_name: str
    section: str
    section_label: str
    source_type: SourceType
    source_file: str
    excerpt: str


class ChatResponse(BaseModel):
    answer: str
    citations: list[CitationOut] = Field(default_factory=list)
    detected_drugs: list[str] = Field(default_factory=list)
    intent: str
    language: Literal["ar", "en"]
    found: bool
    carried_over: bool = False
    notes: list[str] = Field(default_factory=list)
    disclaimer: str = ""
    session_id: str
    latency_ms: int = Field(description="end-to-end server time for this request")
    timings_ms: dict[str, int] = Field(default_factory=dict, description="per-stage times: stt, rag, tts")
    audio_mp3_b64: str | None = Field(default=None, description="spoken answer (base64, MP3 or WAV per audio_mime; "
                                                                "the name is kept for compatibility); null if unavailable")
    audio_mime: str | None = Field(default=None, description="audio/mpeg (edge-tts, gTTS) or audio/wav (offline)")
    tts_engine: Literal["edge-tts", "gtts", "windows-sapi"] | None = Field(default=None,
                                                                         description="engine that spoke the answer")


class VoiceChatResponse(ChatResponse):
    transcript: str
    transcript_language: Literal["ar", "en"]


class UploadResponse(BaseModel):
    filename: str
    drug_generic: str
    display_name: str
    brand_names: list[str] = Field(default_factory=list)
    sections_extracted: list[str] = Field(default_factory=list)
    chunks_added: int
    total_chunks: int
    duplicate_skipped: bool
    is_new_drug: bool
    source_type: SourceType = "user_upload"
    method: str = Field(description="pdf_text | pdf_text+llm_structuring | pdf_text+vision_ocr | vision_ocr")
    pages_total: int
    pages_ocr: int
    seconds: float

"""Central configuration: paths and environment-driven settings."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR: Path = PROJECT_ROOT / "data"
LEAFLETS_DIR: Path = DATA_DIR / "leaflets"
RAW_CACHE_DIR: Path = DATA_DIR / "raw"
INDEX_DIR: Path = DATA_DIR / "index"
BRAND_MAPPING_PATH: Path = DATA_DIR / "brand_mapping.json"
MODEL_CACHE_DIR: Path = PROJECT_ROOT / ".cache" / "fastembed"
WHISPER_CACHE_DIR: Path = PROJECT_ROOT / ".cache" / "whisper"
UPLOADS_DIR: Path = DATA_DIR / "uploads"
UPLOAD_REGISTRY_PATH: Path = UPLOADS_DIR / "registry.json"

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

LLMProvider = Literal["llamacpp", "ollama", "gemini"]
STTProvider = Literal["local", "gemini"]
AnswerTranslatorMode = Literal["online", "local", "off"]
LOCAL_PROVIDERS: frozenset[str] = frozenset({"llamacpp", "ollama"})


def _env(name: str, default: str) -> str:
    return (os.getenv(name) or default).strip()


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def _provider(name: str, default: str, allowed: tuple[str, ...]) -> str:
    value = _env(name, default).lower()
    if value not in allowed:
        raise ValueError(f"{name}={value!r} is not one of {', '.join(allowed)}")
    return value


def _project_path(name: str, default: str) -> Path:
    path = Path(_env(name, default))
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class Settings:
    """Runtime settings read from the environment (never hardcoded secrets)."""

    # --- answer generation: a local model by default (llama.cpp's llama-server, or Ollama); Gemini is opt-in
    llm_provider: LLMProvider = field(
        default_factory=lambda: _provider("LLM_PROVIDER", "llamacpp", ("llamacpp", "ollama", "gemini")))  # type: ignore[arg-type]
    llm_timeout_s: int = field(default_factory=lambda: _env_int("LLM_TIMEOUT_S", 300))
    rag_top_k: int = field(default_factory=lambda: _env_int("RAG_TOP_K", 0))  # 0 = provider default
    rag_source_chars: int = field(default_factory=lambda: _env_int("RAG_SOURCE_CHARS", 0))  # 0 = provider default

    llama_server_url: str = field(default_factory=lambda: _env("LLAMA_SERVER_URL", "http://127.0.0.1:11434").rstrip("/"))
    llama_server_bin: Path = field(default_factory=lambda: _project_path("LLAMA_SERVER_BIN", "bin/llama/llama-server.exe"))
    llama_model_path: Path = field(
        default_factory=lambda: _project_path("LLAMA_MODEL_PATH", "models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"))
    llama_ctx: int = field(default_factory=lambda: _env_int("LLAMA_CTX", 4096))
    llama_threads: int = field(default_factory=lambda: _env_int("LLAMA_THREADS", 0))  # 0 = llama.cpp default

    ollama_base_url: str = field(default_factory=lambda: _env("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/"))
    ollama_model: str = field(default_factory=lambda: _env("OLLAMA_MODEL", "qwen2.5:1.5b"))
    ollama_num_ctx: int = field(default_factory=lambda: _env_int("OLLAMA_NUM_CTX", 4096))
    ollama_keep_alive: str = field(default_factory=lambda: _env("OLLAMA_KEEP_ALIVE", "60m"))

    gemini_api_key: str | None = field(default_factory=lambda: os.getenv("GEMINI_API_KEY") or None)
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.5-flash"))
    gemini_fallback_model: str | None = field(default_factory=lambda: os.getenv("GEMINI_FALLBACK_MODEL") or None)

    # --- Arabic answers from a local model: answered in English, then only the short answer is translated.
    # online = Google Translate, then MyMemory (deep-translator), with the local model as offline fallback;
    # local = local model only (fully offline); off = the local model writes Arabic itself.
    answer_translator: AnswerTranslatorMode = field(
        default_factory=lambda: _provider("ANSWER_TRANSLATOR", "online", ("online", "local", "off")))  # type: ignore[arg-type]

    # --- speech-to-text: local faster-whisper by default
    stt_provider: STTProvider = field(
        default_factory=lambda: _provider("STT_PROVIDER", "local", ("local", "gemini")))  # type: ignore[arg-type]
    whisper_model: str = field(default_factory=lambda: _env("WHISPER_MODEL", "tiny"))
    whisper_compute_type: str = field(default_factory=lambda: _env("WHISPER_COMPUTE_TYPE", "int8"))
    whisper_beam_size: int = field(default_factory=lambda: _env_int("WHISPER_BEAM_SIZE", 1))

    openfda_api_key: str | None = field(default_factory=lambda: os.getenv("OPENFDA_API_KEY") or None)
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
    )

    @property
    def is_local(self) -> bool:
        return self.llm_provider in LOCAL_PROVIDERS

    @property
    def llama_model_name(self) -> str:
        """'Qwen2.5-1.5B-Instruct-Q4_K_M' (the GGUF file name, also the server's model alias)."""
        return self.llama_model_path.stem

    @property
    def top_k(self) -> int:
        """Chunks sent to the LLM: 4 short ones for a small local model (prompt processing on CPU is the main
        cost; see `source_chars`), 8 for the cloud model."""
        if self.rag_top_k > 0:
            return self.rag_top_k
        return 4 if self.is_local else 8

    @property
    def source_chars(self) -> int:
        """Longest excerpt of one chunk sent to the model (0 = whole chunk). Local models get the sentences most
        relevant to the question, which keeps prompts ~600 tokens and answers around 15-25 s on this CPU."""
        if self.rag_source_chars > 0:
            return self.rag_source_chars
        return 480 if self.is_local else 0


def get_settings() -> Settings:
    return Settings()

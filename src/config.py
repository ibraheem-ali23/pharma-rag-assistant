"""Central configuration: paths and environment-driven settings."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR: Path = PROJECT_ROOT / "data"
LEAFLETS_DIR: Path = DATA_DIR / "leaflets"
RAW_CACHE_DIR: Path = DATA_DIR / "raw"
INDEX_DIR: Path = DATA_DIR / "index"
BRAND_MAPPING_PATH: Path = DATA_DIR / "brand_mapping.json"
MODEL_CACHE_DIR: Path = PROJECT_ROOT / ".cache" / "fastembed"
UPLOADS_DIR: Path = DATA_DIR / "uploads"
UPLOAD_REGISTRY_PATH: Path = UPLOADS_DIR / "registry.json"

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_API_URL = "http://127.0.0.1:8000"


@dataclass(frozen=True)
class Settings:
    """Runtime settings read from the environment (never hardcoded secrets)."""

    gemini_api_key: str | None = field(default_factory=lambda: os.getenv("GEMINI_API_KEY") or None)
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.5-flash"))
    gemini_fallback_model: str | None = field(default_factory=lambda: os.getenv("GEMINI_FALLBACK_MODEL") or None)
    openfda_api_key: str | None = field(default_factory=lambda: os.getenv("OPENFDA_API_KEY") or None)
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
    )
    api_url: str = field(default_factory=lambda: (os.getenv("PHARMALENS_API_URL") or DEFAULT_API_URL).rstrip("/"))


def get_settings() -> Settings:
    return Settings()

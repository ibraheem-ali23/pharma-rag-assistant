"""Provider-neutral LLM interface: content parts, errors, client protocols and the provider factory.

Three providers implement `LLMClient`:
* `LlamaCppClient` (src/rag/llamacpp_client.py) - the default: llama.cpp's `llama-server` running a small GGUF
  model on this machine (OpenAI-compatible API); no data leaves the computer.
* `OllamaClient` (src/rag/ollama_client.py) - local alternative when Ollama is installed (LLM_PROVIDER=ollama).
* `GeminiClient` (src/rag/gemini_client.py) - optional cloud provider, used only when LLM_PROVIDER=gemini.

Media (images, audio) travels as `MediaPart`, so callers never depend on a provider SDK.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from src.config import Settings

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class MediaPart:
    """Inline binary content (an image page or an audio clip) for a multimodal request."""

    data: bytes
    mime_type: str

    @property
    def is_image(self) -> bool:
        return self.mime_type.startswith("image/")


ContentPart = str | MediaPart


@dataclass(frozen=True)
class GenerationStats:
    """Timings a local model server reports for one call (durations in seconds)."""

    model: str
    prompt_tokens: int
    output_tokens: int
    prompt_s: float
    generate_s: float
    total_s: float
    done_reason: str

    @property
    def tokens_per_s(self) -> float:
        return round(self.output_tokens / self.generate_s, 1) if self.generate_s else 0.0


class LLMError(RuntimeError):
    pass


class LLMQuotaError(LLMError):
    """Every configured model has exhausted its (daily) quota (cloud providers only)."""


class LLMUnavailableError(LLMError):
    """Transient failure that outlasted the retries (server down / overloaded / network): worth retrying later."""


class LLMClient(Protocol):
    """Anything that can turn (system prompt, content parts, JSON schema) into a JSON object."""

    model: str

    def generate_json(self, system: str, parts: list[ContentPart], schema: dict[str, Any]) -> dict[str, Any]: ...


class TextGenerator(Protocol):
    """Optional plain-text generation (no JSON schema): used for the short Arabic translation pass."""

    def generate_text(self, system: str, text: str, max_tokens: int = 500) -> str: ...


def accepts_images(llm: object) -> bool:
    """Whether the client can read images itself (only the cloud provider; local OCR handles them otherwise)."""
    return bool(getattr(llm, "accepts_images", False))


def image_part(data: bytes, mime_type: str) -> MediaPart:
    return MediaPart(data=data, mime_type=mime_type)


def media_part(data: bytes, mime_type: str) -> MediaPart:
    return MediaPart(data=data, mime_type=mime_type)


def create_llm(settings: Settings) -> LLMClient | None:
    """The configured answer model, or None when the cloud provider was chosen without an API key."""
    if settings.llm_provider == "gemini":
        if not settings.gemini_api_key:
            log.warning("LLM_PROVIDER=gemini but GEMINI_API_KEY is not set: answers will be unavailable")
            return None
        from src.rag.gemini_client import GeminiClient  # cloud SDK imported only when actually used

        return GeminiClient()
    if settings.llm_provider == "ollama":
        from src.rag.ollama_client import OllamaClient

        return OllamaClient(base_url=settings.ollama_base_url, model=settings.ollama_model,
                            timeout_s=settings.llm_timeout_s, num_ctx=settings.ollama_num_ctx,
                            keep_alive=settings.ollama_keep_alive)
    from src.rag.llamacpp_client import LlamaCppClient

    return LlamaCppClient(base_url=settings.llama_server_url, model=settings.llama_model_name,
                          timeout_s=settings.llm_timeout_s)


PROVIDER_NAMES: dict[str, str] = {"llamacpp": "llama.cpp", "ollama": "Ollama", "gemini": "Gemini"}


def describe_llm(llm: LLMClient | None, settings: Settings) -> str:
    """Human label for the status badge, e.g. 'Local: Qwen2.5-1.5B-Instruct-Q4_K_M (llama.cpp)'."""
    defaults = {"llamacpp": settings.llama_model_name, "ollama": settings.ollama_model,
                "gemini": settings.gemini_model}
    model = llm.model if llm is not None else defaults[settings.llm_provider]
    where = "Local" if settings.is_local else "Cloud"
    return f"{where}: {model} ({PROVIDER_NAMES[settings.llm_provider]})"

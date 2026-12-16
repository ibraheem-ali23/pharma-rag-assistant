"""Optional local provider (LLM_PROVIDER=ollama): an Ollama server called over its REST API with httpx.

* `generate_json` -> POST /api/chat, stream=False, `format=<JSON schema>` (grammar-constrained structured output),
  temperature 0.1 for faithful grounding. Text only: leaflet images are read by the local Windows OCR.
* `warm_up` loads the model into memory (an empty `messages` list) so the first question is not a cold start.

Verified against Ollama 0.40 (`/api/chat`, `/api/tags`, `/api/version`) and httpx 0.29.
"""
from __future__ import annotations

import json
import logging
import random
import time
from typing import Any

import httpx

from src.rag.llm import ContentPart, GenerationStats, LLMError, LLMUnavailableError, MediaPart

log = logging.getLogger(__name__)


def ollama_stats(body: dict[str, Any]) -> GenerationStats:
    ns = 1e-9
    return GenerationStats(
        model=str(body.get("model", "")),
        prompt_tokens=int(body.get("prompt_eval_count") or 0),
        output_tokens=int(body.get("eval_count") or 0),
        prompt_s=round((body.get("prompt_eval_duration") or 0) * ns, 2),
        generate_s=round((body.get("eval_duration") or 0) * ns, 2),
        total_s=round((body.get("total_duration") or 0) * ns, 2),
        done_reason=str(body.get("done_reason") or ""),
    )


def not_running_message(base_url: str) -> str:
    return (f"Ollama is not running at {base_url}. Start it with `ollama serve` (or open the Ollama app), "
            f"then retry.")


class OllamaClient:
    """JSON-mode client for a local Ollama server (implements `LLMClient`)."""

    provider = "ollama"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen2.5:1.5b",
        timeout_s: float = 300.0,
        num_ctx: int = 4096,
        keep_alive: str = "60m",
        temperature: float = 0.1,
        max_retries: int = 2,
        num_predict: int = 1024,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive
        self.temperature = temperature
        self.max_retries = max(1, max_retries)
        self.num_predict = num_predict
        self.last_stats: GenerationStats | None = None
        self._http = httpx.Client(base_url=self.base_url, timeout=httpx.Timeout(timeout_s, connect=5.0),
                                  transport=transport)

    # ------------------------------------------------------------------ LLMClient
    def generate_json(self, system: str, parts: list[ContentPart], schema: dict[str, Any]) -> dict[str, Any]:
        model = self.model
        body = self._body(model, system, self._text(parts), fmt=schema)
        last_error = ""
        for attempt in range(1, self.max_retries + 1):
            content = self._chat(body)
            try:
                result = json.loads(content)
            except json.JSONDecodeError:
                last_error = f"invalid JSON ({len(content)} chars, done_reason={self._done_reason()})"
                log.warning("Ollama %s returned %s (attempt %d)", model, last_error, attempt)
                continue
            if isinstance(result, dict):
                return result
            last_error = f"expected a JSON object, got {type(result).__name__}"
        raise LLMError(f"Ollama {model}: {last_error}")

    # ------------------------------------------------------------------ server helpers
    def is_running(self) -> bool:
        try:
            return self._http.get("/api/version", timeout=3.0).status_code == 200
        except httpx.HTTPError:
            return False

    def installed_models(self) -> list[str]:
        try:
            resp = self._http.get("/api/tags", timeout=5.0)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMUnavailableError(not_running_message(self.base_url)) from exc
        return [str(m.get("name", "")) for m in resp.json().get("models", [])]

    def warm_up(self, model: str | None = None) -> float:
        """Load a model into memory (Ollama loads it on an empty chat). Returns seconds taken."""
        t0 = time.perf_counter()
        self._chat({"model": model or self.model, "messages": [], "keep_alive": self.keep_alive}, expect_message=False)
        return round(time.perf_counter() - t0, 2)

    def generate_text(self, system: str, text: str, max_tokens: int = 500) -> str:
        """Plain-text completion without a JSON format (e.g. translating a short answer)."""
        return self._chat(self._body(self.model, system, text, fmt=None, num_predict=max_tokens)).strip()

    # ------------------------------------------------------------------ internals
    @staticmethod
    def _text(parts: list[ContentPart]) -> str:
        media = [p.mime_type for p in parts if isinstance(p, MediaPart)]
        if media:
            raise LLMError(f"the local text model cannot read {', '.join(media)} (images use the local OCR)")
        return "\n\n".join(p for p in parts if isinstance(p, str))

    def _body(self, model: str, system: str, text: str, fmt: dict[str, Any] | None,
              num_predict: int | None = None) -> dict[str, Any]:
        user: dict[str, Any] = {"role": "user", "content": text}
        body: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "system", "content": system}, user],
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": self.temperature, "num_ctx": self.num_ctx,
                        "num_predict": num_predict or self.num_predict},
        }
        if fmt is not None:
            body["format"] = fmt
        return body

    def _done_reason(self) -> str:
        return self.last_stats.done_reason if self.last_stats else "?"

    def _chat(self, body: dict[str, Any], expect_message: bool = True) -> str:
        model = str(body.get("model"))
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self._http.post("/api/chat", json=body)
            except httpx.ConnectError as exc:
                raise LLMUnavailableError(not_running_message(self.base_url)) from exc
            except httpx.TimeoutException as exc:
                raise LLMUnavailableError(f"Ollama {model} did not answer in time ({exc.__class__.__name__}); "
                                          f"the machine may be overloaded") from exc
            except httpx.HTTPError as exc:
                if attempt == self.max_retries:
                    raise LLMUnavailableError(f"Ollama request failed: {exc}") from exc
                time.sleep(1.0 + random.uniform(0.0, 0.5))
                continue

            if resp.status_code == 404:
                raise LLMError(f"Ollama model '{model}' is not installed. Run: ollama pull {model}")
            if resp.status_code >= 500:
                log.warning("Ollama %s HTTP %d (attempt %d): %s", model, resp.status_code, attempt, resp.text[:200])
                if attempt == self.max_retries:
                    raise LLMUnavailableError(f"Ollama {model} failed with HTTP {resp.status_code}: {resp.text[:200]}")
                time.sleep(min(2.0**attempt, 8.0) + random.uniform(0.0, 0.5))
                continue
            if resp.status_code != 200:
                raise LLMError(f"Ollama {model} rejected the request (HTTP {resp.status_code}): {resp.text[:200]}")

            data = resp.json()
            self.last_stats = ollama_stats(data)
            if expect_message:
                log.info("ollama %s: %d prompt tok in %.1fs, %d output tok in %.1fs (total %.1fs)", model,
                         self.last_stats.prompt_tokens, self.last_stats.prompt_s, self.last_stats.output_tokens,
                         self.last_stats.generate_s, self.last_stats.total_s)
            return str((data.get("message") or {}).get("content", ""))
        raise LLMUnavailableError(f"Ollama {model} failed after {self.max_retries} attempts")

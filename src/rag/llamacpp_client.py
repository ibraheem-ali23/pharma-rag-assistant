"""Default local provider: llama.cpp's `llama-server` (OpenAI-compatible API) running a small GGUF model on CPU.

* `generate_json` -> POST /v1/chat/completions, stream=false, temperature 0.1, and
  `response_format={"type": "json_schema", ...}`, which llama-server compiles into a grammar so the reply is always
  schema-valid JSON.
* `is_running` -> GET /health (200 once the model is loaded, 503 while it is still loading).
* `warm_up` -> a one-token request so the first viva question does not pay for a cold prompt cache.

The server is started by scripts/launch.py (src/rag/llama_server.py). Verified against llama.cpp server builds
that expose `/health`, `/v1/models` and `/v1/chat/completions` with `timings` in the response, and httpx 0.29.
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


def not_running_message(base_url: str) -> str:
    return (f"The local model server (llama-server) is not running at {base_url}. Start PharmaLens with run.bat "
            f"(it starts the model server automatically), then retry.")


def llamacpp_stats(model: str, body: dict[str, Any], wall_s: float) -> GenerationStats:
    timings = body.get("timings") or {}
    usage = body.get("usage") or {}
    choice = (body.get("choices") or [{}])[0]
    return GenerationStats(
        model=model,
        prompt_tokens=int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0),
        output_tokens=int(timings.get("predicted_n") or usage.get("completion_tokens") or 0),
        prompt_s=round(float(timings.get("prompt_ms") or 0) / 1000, 2),
        generate_s=round(float(timings.get("predicted_ms") or 0) / 1000, 2),
        total_s=round(wall_s, 2),
        done_reason=str(choice.get("finish_reason") or ""),
    )


REPEAT_PENALTY = 1.1

class LlamaCppClient:
    """JSON-mode client for a local llama-server (implements `LLMClient`)."""

    provider = "llamacpp"
    accepts_images = False

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "Qwen2.5-1.5B-Instruct-Q4_K_M",
        timeout_s: float = 300.0,
        temperature: float = 0.1,
        max_tokens: int = 700,
        max_retries: int = 2,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max(1, max_retries)
        self.last_stats: GenerationStats | None = None
        self._http = httpx.Client(base_url=self.base_url, timeout=httpx.Timeout(timeout_s, connect=5.0),
                                  transport=transport)

    # ------------------------------------------------------------------ LLMClient
    def generate_json(self, system: str, parts: list[ContentPart], schema: dict[str, Any]) -> dict[str, Any]:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": self._text(parts)}],
            "stream": False,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "repeat_penalty": REPEAT_PENALTY,  # llama.cpp sampler option: stops small models looping a sentence
            "response_format": {"type": "json_schema", "json_schema": {"name": "reply", "schema": schema}},
        }
        last_error = ""
        for attempt in range(1, self.max_retries + 1):
            content = self._chat(body)
            try:
                result = json.loads(content)
            except json.JSONDecodeError:
                reason = self.last_stats.done_reason if self.last_stats else "?"
                last_error = f"invalid JSON ({len(content)} chars, finish_reason={reason})"
                log.warning("llama-server returned %s (attempt %d)", last_error, attempt)
                continue
            if isinstance(result, dict):
                return result
            last_error = f"expected a JSON object, got {type(result).__name__}"
        raise LLMError(f"local model {self.model}: {last_error}")

    def generate_text(self, system: str, text: str, max_tokens: int = 500) -> str:
        """Plain-text completion without a JSON grammar (e.g. translating a short answer)."""
        return self._chat({
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}],
            "stream": False, "temperature": self.temperature, "max_tokens": max_tokens,
            "repeat_penalty": REPEAT_PENALTY,
        }).strip()

    # ------------------------------------------------------------------ server helpers
    def is_running(self) -> bool:
        """True once the server is up AND the model is loaded."""
        try:
            return self._http.get("/health", timeout=3.0).status_code == 200
        except httpx.HTTPError:
            return False

    def warm_up(self) -> float:
        t0 = time.perf_counter()
        self._chat({"model": self.model, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 1,
                    "stream": False})
        return round(time.perf_counter() - t0, 2)

    # ------------------------------------------------------------------ internals
    @staticmethod
    def _text(parts: list[ContentPart]) -> str:
        media = [p.mime_type for p in parts if isinstance(p, MediaPart)]
        if media:
            raise LLMError(f"the local text model cannot read {', '.join(media)} (images use the local OCR)")
        return "\n\n".join(p for p in parts if isinstance(p, str))

    def _chat(self, body: dict[str, Any]) -> str:
        for attempt in range(1, self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = self._http.post("/v1/chat/completions", json=body)
            except httpx.ConnectError as exc:
                raise LLMUnavailableError(not_running_message(self.base_url)) from exc
            except httpx.TimeoutException as exc:
                raise LLMUnavailableError(f"the local model did not answer in time ({exc.__class__.__name__}); "
                                          f"the computer may be busy") from exc
            except httpx.HTTPError as exc:
                if attempt == self.max_retries:
                    raise LLMUnavailableError(f"local model request failed: {exc}") from exc
                time.sleep(1.0 + random.uniform(0.0, 0.5))
                continue

            if resp.status_code == 503:  # model still loading, or every slot busy
                log.warning("llama-server busy/loading (attempt %d): %s", attempt, resp.text[:160])
                if attempt == self.max_retries:
                    raise LLMUnavailableError("the local model is still loading - please retry in a few seconds")
                time.sleep(min(2.0**attempt, 8.0))
                continue
            if resp.status_code >= 500:
                log.warning("llama-server HTTP %d (attempt %d): %s", resp.status_code, attempt, resp.text[:200])
                if attempt == self.max_retries:
                    raise LLMUnavailableError(f"local model failed with HTTP {resp.status_code}: {resp.text[:200]}")
                time.sleep(min(2.0**attempt, 8.0) + random.uniform(0.0, 0.5))
                continue
            if resp.status_code != 200:
                raise LLMError(f"local model rejected the request (HTTP {resp.status_code}): {resp.text[:200]}")

            data = resp.json()
            self.last_stats = llamacpp_stats(self.model, data, time.perf_counter() - t0)
            log.info("llama.cpp %s: %d prompt tok in %.1fs, %d output tok in %.1fs (%.1f tok/s, total %.1fs)",
                     self.model, self.last_stats.prompt_tokens, self.last_stats.prompt_s,
                     self.last_stats.output_tokens, self.last_stats.generate_s, self.last_stats.tokens_per_s,
                     self.last_stats.total_s)
            choices = data.get("choices") or [{}]
            return str((choices[0].get("message") or {}).get("content") or "")
        raise LLMUnavailableError(f"local model failed after {self.max_retries} attempts")

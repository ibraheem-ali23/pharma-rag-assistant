"""Gemini client wrapper (google-genai) returning schema-validated JSON, with retries.

Verified against google-genai 3.9.0: `GenerateContentConfig(response_json_schema=..., thinking_config=...)`,
`types.Part.from_bytes(data=..., mime_type=...)`, `HttpOptions(timeout=<ms>)`.
"""
from __future__ import annotations

import json
import logging
import random
import re
import time
from typing import Any, Protocol

from google import genai
from google.genai import errors, types

from src.config import get_settings

log = logging.getLogger(__name__)

ContentPart = str | types.Part


class LLMError(RuntimeError):
    pass


class LLMQuotaError(LLMError):
    """Every configured model has exhausted its (daily) quota."""


class LLMUnavailableError(LLMError):
    """Transient failure that outlasted the retries (model overloaded / 5xx / network): worth retrying later."""


class LLMClient(Protocol):
    """Anything that can turn (system prompt, content parts, JSON schema) into a JSON object."""

    model: str

    def generate_json(self, system: str, parts: list[ContentPart], schema: dict[str, Any]) -> dict[str, Any]: ...


def image_part(data: bytes, mime_type: str) -> types.Part:
    return types.Part.from_bytes(data=data, mime_type=mime_type)


_RETRY_DELAY_RE = re.compile(r"retryDelay'?\"?:\s*'?\"?(\d+)s")
MAX_INLINE_WAIT_S = 30  # longer quota waits (e.g. daily limits) switch model instead of sleeping


def _retry_delay_s(exc: Exception) -> int | None:
    m = _RETRY_DELAY_RE.search(str(exc))
    return int(m.group(1)) if m else None


class GeminiClient:
    """JSON-mode Gemini client.

    * Tries the lowest-latency thinking setting each model accepts (remembered per model).
    * Retries transient failures (5xx "high demand", short 429s, disconnects) with jittered backoff.
    * On a long quota block (free tier: requests/day per model) switches to GEMINI_FALLBACK_MODEL.
    * A model still overloaded after its retries also hands over to the next available model.
    """

    _THINKING_OPTIONS: tuple[types.ThinkingConfig | None, ...] = (
        types.ThinkingConfig(thinking_budget=0),
        types.ThinkingConfig(thinking_level="low"),
        None,
    )
    _exhausted_until: dict[str, float] = {}  # model -> unix time its quota block ends (shared per process)

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        fallback_models: list[str] | None = None,
        timeout_s: float = 90.0,
        max_retries: int = 4,
        temperature: float = 0.1,
    ) -> None:
        settings = get_settings()
        key = api_key or settings.gemini_api_key
        if not key:
            raise LLMError("GEMINI_API_KEY is not set (see .env.example)")
        self.models = [model or settings.gemini_model]
        fallbacks = fallback_models if fallback_models is not None else (
            [settings.gemini_fallback_model] if settings.gemini_fallback_model else [])
        self.models += [m for m in fallbacks if m not in self.models]
        self.max_retries = max_retries
        self.temperature = temperature
        self._thinking_idx: dict[str, int] = {}
        self._client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))

    @property
    def model(self) -> str:
        """The model currently used (first one not quota-blocked)."""
        return next((m for m in self.models if self._exhausted_until.get(m, 0) <= time.time()), self.models[0])

    def _config(self, system: str, schema: dict[str, Any], thinking: types.ThinkingConfig | None) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            system_instruction=system,
            temperature=self.temperature,
            response_mime_type="application/json",
            response_json_schema=schema,
            thinking_config=thinking,
        )

    def generate_json(self, system: str, parts: list[ContentPart], schema: dict[str, Any]) -> dict[str, Any]:
        last_exc: Exception | None = None
        overloaded: LLMUnavailableError | None = None
        for model in self.models:
            if self._exhausted_until.get(model, 0) > time.time():
                continue
            try:
                return self._generate_with(model, system, parts, schema)
            except LLMQuotaError as exc:
                last_exc = exc
                log.warning("Gemini model %s quota exhausted; trying fallback", model)
            except LLMUnavailableError as exc:
                overloaded = exc
                log.warning("Gemini model %s unavailable after retries; trying fallback", model)
        if overloaded is not None:  # at least one model exists with quota left: the failure is temporary
            raise overloaded
        raise LLMQuotaError(f"all Gemini models are quota-limited ({', '.join(self.models)}): {last_exc}")

    def _generate_with(self, model: str, system: str, parts: list[ContentPart], schema: dict[str, Any]) -> dict[str, Any]:
        last_exc: Exception | None = None
        transient = False
        options = list(self._THINKING_OPTIONS[self._thinking_idx.get(model, 0):])
        attempt = 0
        while attempt < self.max_retries and options:
            attempt += 1
            thinking = options[0]
            wait = min(2.0**attempt, 10.0) + random.uniform(0.0, 0.5)
            try:
                resp = self._client.models.generate_content(
                    model=model, contents=parts, config=self._config(system, schema, thinking)
                )
                self._thinking_idx[model] = self._THINKING_OPTIONS.index(thinking)
                return json.loads(resp.text or "")
            except errors.APIError as exc:
                last_exc = exc
                code = getattr(exc, "code", None)
                log.warning("Gemini %s API error %s (attempt %d)", model, code, attempt)
                if code == 400 and len(options) > 1:  # unsupported thinking option -> try the next one
                    options.pop(0)
                    attempt -= 1
                    continue
                if code == 429:
                    delay = _retry_delay_s(exc)
                    if delay is None or delay > MAX_INLINE_WAIT_S or "per day" in str(exc).lower():
                        self._exhausted_until[model] = time.time() + (delay or 3600)
                        raise LLMQuotaError(str(exc)) from exc
                    wait, transient = float(delay), True
                elif code in (500, 502, 503, 504):
                    transient = True
                else:
                    transient = False
                    break
            except (json.JSONDecodeError, ValueError) as exc:
                last_exc, transient = exc, False
                log.warning("Gemini returned invalid JSON (attempt %d)", attempt)
            except Exception as exc:  # transport errors (disconnects, timeouts) from the HTTP layer
                last_exc, transient = exc, True
                log.warning("Gemini transport error %s (attempt %d)", type(exc).__name__, attempt)
            if attempt < self.max_retries:  # never sleep after the final attempt
                time.sleep(wait)
        error = LLMUnavailableError if transient else LLMError
        raise error(f"Gemini request failed: {last_exc}") from last_exc

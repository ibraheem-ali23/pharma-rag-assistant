"""Typed HTTP client the Streamlit UI uses to talk to the PharmaLens FastAPI backend."""
from __future__ import annotations

import time
from typing import Any

import httpx
from pydantic import BaseModel

from backend.schemas import ChatResponse, DrugsResponse, ErrorResponse, HealthResponse, UploadResponse, VoiceChatResponse


class APIError(RuntimeError):
    """A non-2xx backend response, carrying its friendly bilingual message."""

    def __init__(self, status: int, code: str, message: str, message_ar: str = "", transcript: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.message_ar = message_ar or message
        self.transcript = transcript  # voice-chat: the question was heard even though answering failed


class QuotaExceededError(APIError):
    """HTTP 429: the Gemini daily quota is exhausted."""


class BackendUnavailableError(APIError):
    """The backend could not be reached at all."""


class PharmaLensAPI:
    def __init__(
        self,
        base_url: str,
        timeout_s: float = 180.0,
        retries: int = 1,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.retries = retries
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout_s, connect=5.0),
            transport=transport,
        )

    # ------------------------------------------------------------------ endpoints
    def health(self) -> HealthResponse:
        return self._call("GET", "/health", HealthResponse, idempotent=True, timeout=10.0)

    def drugs(self, q: str | None = None) -> DrugsResponse:
        params = {"q": q} if q else None
        return self._call("GET", "/drugs", DrugsResponse, params=params, idempotent=True, timeout=15.0)

    def chat(self, query: str, session_id: str, include_audio: bool = False) -> ChatResponse:
        body = {"query": query, "session_id": session_id, "include_audio": include_audio}
        return self._call("POST", "/chat", ChatResponse, json=body)

    def voice_chat(
        self, audio: bytes, session_id: str, filename: str = "question.wav", mime_type: str = "audio/wav",
        include_audio: bool = True,
    ) -> VoiceChatResponse:
        return self._call(
            "POST", "/voice-chat", VoiceChatResponse,
            files={"audio": (filename, audio, mime_type)},
            data={"session_id": session_id, "include_audio": str(include_audio).lower()},
        )

    def upload_leaflet(
        self, data: bytes, filename: str, mime_type: str = "application/octet-stream", drug_name: str | None = None,
    ) -> UploadResponse:
        form = {"drug_name": drug_name.strip()} if drug_name and drug_name.strip() else None
        return self._call("POST", "/upload-leaflet", UploadResponse,
                          files={"file": (filename, data, mime_type)}, data=form)

    # ------------------------------------------------------------------ transport
    def _call[M: BaseModel](
        self, method: str, path: str, model: type[M], idempotent: bool = False, **kwargs: Any
    ) -> M:
        attempts = 1 + (self.retries if idempotent else 0)  # never replay a POST (it may spend LLM quota)
        for attempt in range(attempts):
            try:
                resp = self._client.request(method, path, **kwargs)
                break
            except httpx.TransportError as exc:
                if attempt + 1 >= attempts:
                    raise BackendUnavailableError(
                        0, "backend_unavailable",
                        f"The PharmaLens backend is not reachable at {self.base_url} ({type(exc).__name__}).",
                        f"تعذّر الاتصال بخادم PharmaLens على {self.base_url}.",
                    ) from exc
                time.sleep(0.5 * (attempt + 1))
        if resp.is_success:
            return model.model_validate(resp.json())
        raise _to_error(resp)


def _to_error(resp: httpx.Response) -> APIError:
    try:
        err = ErrorResponse.model_validate(resp.json())
        code, message, message_ar, transcript = err.error, err.message, err.message_ar, err.transcript
    except Exception:  # validation errors (422) and non-JSON bodies
        code, message, message_ar = f"http_{resp.status_code}", f"Request failed (HTTP {resp.status_code}).", ""
        transcript = None
    cls = QuotaExceededError if resp.status_code == 429 else APIError
    return cls(resp.status_code, code, message, message_ar, transcript)

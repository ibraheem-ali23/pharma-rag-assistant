"""PharmaLens FastAPI backend.

The hybrid index and RAG engine are loaded ONCE in the lifespan handler and shared by every request.
Endpoints are plain `def` functions: FastAPI runs them in its threadpool, so blocking work (embeddings, the
local model server, Windows OCR, faster-whisper, edge-tts / gTTS / SAPI) never stalls the event loop. The single-page web app in `frontend/` is served at `/`
(assets under `/static`), so one server is all the project needs.

Run:  uvicorn backend.main:app --host 127.0.0.1 --port 8000   ->   open http://127.0.0.1:8000
"""
from __future__ import annotations

import base64
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from backend.schemas import (
    ChatRequest, ChatResponse, CitationOut, DrugsResponse, ErrorResponse, HealthResponse, TTSRequest,
    UploadResponse, VoiceChatResponse,
)
from backend.services import Services, build_services
from src.ingestion.uploader import IMAGE_MIME, MAX_UPLOAD_BYTES, UploadError
from src.rag.engine import RAGResponse
from src.rag.llm import LLMError, LLMQuotaError
from src.rag.prompts import section_label
from src.voice.audio_handler import MAX_AUDIO_BYTES, AudioError

log = logging.getLogger("pharmalens.api")

FRONTEND_DIR: Path = Path(__file__).resolve().parent.parent / "frontend"
NO_CACHE: dict[str, str] = {"Cache-Control": "no-cache"}

UPLOAD_EXTENSIONS: frozenset[str] = frozenset({".pdf", *IMAGE_MIME})

MESSAGES: dict[str, tuple[str, str]] = {
    "quota_exhausted": (
        "PharmaLens has reached today's cloud AI usage limit (Gemini quota). Safety checks and the drug list still "
        "work — please try the question again later, or switch to the local model (LLM_PROVIDER=llamacpp).",
        "وصل PharmaLens إلى حد الاستخدام اليومي المجاني لخدمة الذكاء الاصطناعي. ما زالت فحوصات الأمان وقائمة "
        "الأدوية تعمل — يُرجى إعادة المحاولة لاحقًا أو غدًا.",
    ),
    "llm_unavailable": (
        "The local answer model is not available right now (is the model server running? start PharmaLens with "
        "run.bat). Please try again in a moment.",
        "نموذج الإجابة المحلي غير متاح حاليًا (هل خادم النموذج يعمل؟ شغّل PharmaLens باستخدام run.bat). "
        "يُرجى المحاولة مرة أخرى بعد قليل.",
    ),
    "bad_audio": ("The recording could not be used: {detail}.", "تعذّر استخدام التسجيل الصوتي: {detail}."),
    "bad_upload": ("The leaflet could not be indexed: {detail}.", "تعذّرت فهرسة النشرة: {detail}."),
    "unsupported_media_type": (
        "Unsupported file type — upload a PDF, JPG, PNG or WEBP leaflet.",
        "نوع الملف غير مدعوم — يُرجى رفع نشرة بصيغة PDF أو JPG أو PNG أو WEBP.",
    ),
    "tts_unavailable": (
        "Voice playback is temporarily unavailable. The written answer is unaffected.",
        "تشغيل الصوت غير متاح مؤقتًا. الإجابة المكتوبة لم تتأثر.",
    ),
    "internal_error": (
        "Something went wrong while processing the request. Please try again.",
        "حدث خطأ أثناء معالجة الطلب. يُرجى المحاولة مرة أخرى.",
    ),
}

STATUS: dict[str, int] = {
    "quota_exhausted": 429, "llm_unavailable": 503, "bad_audio": 400, "bad_upload": 400,
    "unsupported_media_type": 415, "tts_unavailable": 503, "internal_error": 500,
}

ERROR_RESPONSES: dict[int | str, dict[str, object]] = {
    code: {"model": ErrorResponse} for code in sorted(set(STATUS.values()))
}


def error_response(code: str, detail: str = "", transcript: str | None = None,
                   detail_ar: str | None = None) -> JSONResponse:
    en, ar = MESSAGES[code]
    body = ErrorResponse(error=code, message=en.format(detail=detail),
                         message_ar=ar.format(detail=detail_ar if detail_ar is not None else detail),
                         transcript=transcript)
    return JSONResponse(status_code=STATUS[code], content=body.model_dump(exclude_none=True))


def _register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(LLMQuotaError)
    async def _quota(_: Request, exc: LLMQuotaError) -> JSONResponse:
        log.warning("LLM quota exhausted: %s", str(exc)[:200])
        return error_response("quota_exhausted")

    @app.exception_handler(LLMError)
    async def _llm(_: Request, exc: LLMError) -> JSONResponse:
        log.error("LLM failure: %s", str(exc)[:300])
        return error_response("llm_unavailable")

    @app.exception_handler(AudioError)
    async def _audio(_: Request, exc: AudioError) -> JSONResponse:
        return error_response("bad_audio", str(exc), detail_ar=exc.message_ar)

    @app.exception_handler(UploadError)
    async def _upload(_: Request, exc: UploadError) -> JSONResponse:
        return error_response("bad_upload", str(exc), detail_ar=exc.message_ar)

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        log.exception("Unhandled error on %s %s", request.method, request.url.path)  # traceback stays server-side
        return error_response("internal_error")


def get_services(request: Request) -> Services:
    return request.app.state.services


ServicesDep = Annotated[Services, Depends(get_services)]


# ----------------------------------------------------------------------------- helpers

def _read_limited(upload: UploadFile, limit: int) -> bytes:
    data = upload.file.read(limit + 1)
    if len(data) > limit:
        raise UploadError(f"file too large (max {limit // (1024 * 1024)} MB)",
                          f"الملف كبير جدًا (الحد الأقصى {limit // (1024 * 1024)} ميجابايت)")
    return data


def _raise_for_engine_error(result: RAGResponse) -> None:
    """The engine degrades gracefully with an in-band message; the API turns that into a proper status code."""
    if result.error == "quota_exhausted":
        raise LLMQuotaError("engine reported quota exhaustion")
    if result.error:
        raise LLMError(f"engine reported {result.error}")


def _engine_error_code(result: RAGResponse) -> str | None:
    if not result.error:
        return None
    log.error("answer generation failed: %s", result.error)
    return "quota_exhausted" if result.error == "quota_exhausted" else "llm_unavailable"


def _speak(services: Services, result: RAGResponse, timings: dict[str, int]) -> dict[str, str | None]:
    """Response fields of the spoken answer (base64 audio, MIME type, engine), all None if every engine failed."""
    t0 = time.perf_counter()
    speech = services.tts.synthesize_audio(result.answer, result.language)
    timings["tts"] = int((time.perf_counter() - t0) * 1000)
    if speech is None:
        return NO_AUDIO
    return {"audio_mp3_b64": base64.b64encode(speech.data).decode("ascii"), "audio_mime": speech.mime_type,
            "tts_engine": speech.engine}


NO_AUDIO: dict[str, str | None] = {"audio_mp3_b64": None, "audio_mime": None, "tts_engine": None}


def _chat_payload(result: RAGResponse, session_id: str, timings: dict[str, int]) -> dict[str, object]:
    return {
        "answer": result.answer,
        "citations": [
            CitationOut(source_id=c.source_id, drug_generic=c.drug_generic, display_name=c.display_name,
                        section=c.section, section_label=section_label(c.section, result.language),
                        source_type=c.source_type, source_file=c.source_file, excerpt=c.excerpt)  # type: ignore[arg-type]
            for c in result.citations
        ],
        "detected_drugs": result.drugs,
        "intent": result.intent,
        "language": result.language,
        "found": result.found,
        "carried_over": result.carried_over,
        "notes": result.notes,
        "disclaimer": result.disclaimer,
        "session_id": session_id,
        "timings_ms": timings,
    }


# ----------------------------------------------------------------------------- app factory

def create_app(services_factory: Callable[[], Services] = build_services) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        t0 = time.perf_counter()
        services = services_factory()
        app.state.services = services
        log.info("PharmaLens ready in %.1fs: %d drugs, %d chunks, %s", time.perf_counter() - t0,
                 len(services.index.drugs()), len(services.index.chunks), services.model_label)
        yield

    app = FastAPI(
        title="PharmaLens API",
        description="Bilingual (Arabic/English) drug-leaflet assistant running on a local LLM (llama.cpp): grounded "
                    "RAG chat, voice chat and live leaflet uploads. Educational use only — not medical advice.",
        version="4.0.0",
        lifespan=lifespan,
    )
    _register_error_handlers(app)

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(services: ServicesDep) -> HealthResponse:
        index = services.index
        manifest = index.manifest()
        source_types: dict[str, int] = {}
        for c in list(index.chunks.values()):
            source_types[c.source_type] = source_types.get(c.source_type, 0) + 1
        return HealthResponse(
            drugs_indexed=len(index.drugs()),
            total_chunks=len(index.chunks),
            provider=services.settings.llm_provider,
            model=services.model_name,
            model_label=services.model_label,
            ocr_engine=services.ocr_engine,
            fallback_model=services.settings.gemini_fallback_model if services.settings.llm_provider == "gemini"
            else None,
            llm_configured=services.llm is not None,
            llm_reachable=services.llm_reachable(),
            stt_engine=services.stt_engine,
            offline_tts=services.tts.offline is not None,
            embedding_model=str(manifest.get("embedding_model", index.embedder.model_name)),
            source_types=source_types,
        )

    @app.get("/drugs", response_model=DrugsResponse, tags=["knowledge base"])
    def drugs(
        services: ServicesDep,
        q: Annotated[str | None, Query(max_length=100, description="brand or generic name, Arabic or English")] = None,
    ) -> DrugsResponse:
        matches = services.drug_catalog(q)
        return DrugsResponse(count=len(matches), total=len(services.index.drugs()), drugs=matches)

    @app.post("/chat", response_model=ChatResponse, responses=ERROR_RESPONSES, tags=["chat"])
    def chat(req: ChatRequest, services: ServicesDep) -> ChatResponse:
        t0 = time.perf_counter()
        timings: dict[str, int] = {}
        result = services.engine.ask(req.query, session_id=req.session_id)
        timings["rag"] = result.latency_ms
        _raise_for_engine_error(result)
        audio = _speak(services, result, timings) if req.include_audio else NO_AUDIO
        return ChatResponse(**_chat_payload(result, req.session_id, timings), **audio,  # type: ignore[arg-type]
                            latency_ms=int((time.perf_counter() - t0) * 1000))

    @app.post("/voice-chat", response_model=VoiceChatResponse, responses=ERROR_RESPONSES, tags=["chat"])
    def voice_chat(
        services: ServicesDep,
        audio: Annotated[UploadFile, File(description="WAV / MP3 / WEBM / OGG recording")],
        session_id: Annotated[str, Form(min_length=1, max_length=128)] = "default",
        include_audio: Annotated[bool, Form()] = True,
    ) -> VoiceChatResponse | JSONResponse:
        t0 = time.perf_counter()
        try:
            data = _read_limited(audio, MAX_AUDIO_BYTES)
        except UploadError as exc:
            raise AudioError(str(exc), exc.message_ar) from exc
        transcription = services.stt.transcribe(data, audio.filename or "", audio.content_type)
        timings = {"stt": int((time.perf_counter() - t0) * 1000)}

        result = services.engine.ask(transcription.text, session_id=session_id)
        timings["rag"] = result.latency_ms
        if code := _engine_error_code(result):  # keep what was heard, so the UI can retry it as text
            return error_response(code, transcript=transcription.text)
        spoken = _speak(services, result, timings) if include_audio else NO_AUDIO
        return VoiceChatResponse(**_chat_payload(result, session_id, timings), **spoken,  # type: ignore[arg-type]
                                 transcript=transcription.text, transcript_language=transcription.language,
                                 latency_ms=int((time.perf_counter() - t0) * 1000))

    @app.post("/tts", response_class=Response, tags=["chat"],
              responses={200: {"content": {"audio/mpeg": {}, "audio/wav": {}},
                                "description": "MP3 speech (WAV from the offline voice)"},
                         503: {"model": ErrorResponse}})
    def tts(req: TTSRequest, services: ServicesDep) -> Response:
        """Speak any answer on demand (the web app's "Listen" button). Uses no LLM."""
        speech = services.tts.synthesize_audio(req.text, req.language)
        if speech is None:
            return error_response("tts_unavailable")
        return Response(content=speech.data, media_type=speech.mime_type,
                        headers={"X-TTS-Engine": speech.engine, "Cache-Control": "no-store"})

    @app.post("/upload-leaflet", response_model=UploadResponse, responses=ERROR_RESPONSES, tags=["knowledge base"])
    def upload_leaflet(
        services: ServicesDep,
        file: Annotated[UploadFile, File(description="leaflet as PDF, JPG, PNG or WEBP")],
        drug_name: Annotated[str | None, Form(max_length=120)] = None,
    ) -> UploadResponse | JSONResponse:
        filename = Path(file.filename or "leaflet").name
        if Path(filename).suffix.lower() not in UPLOAD_EXTENSIONS:
            return error_response("unsupported_media_type")
        data = _read_limited(file, MAX_UPLOAD_BYTES)
        with services.upload_lock:
            res = services.uploader.ingest(data, filename, drug_name=drug_name)
        return UploadResponse(
            filename=filename,
            drug_generic=res.drug_generic,
            display_name=res.display_name,
            brand_names=services.index.resolver.brands_for(res.drug_generic),
            sections_extracted=res.sections_found,
            chunks_added=res.chunks_added,
            total_chunks=res.total_chunks,
            duplicate_skipped=res.duplicate,
            is_new_drug=res.is_new_drug,
            method=res.method,
            pages_total=res.pages_total,
            pages_ocr=res.pages_ocr,
            seconds=res.seconds,
        )

    if FRONTEND_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

        @app.middleware("http")
        async def revalidate_static(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
            response = await call_next(request)
            if request.url.path.startswith("/static/"):  # always revalidate (cheap 304s), never serve a stale UI
                response.headers["Cache-Control"] = "no-cache"
            return response

        @app.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(FRONTEND_DIR / "index.html", media_type="text/html", headers=NO_CACHE)

    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
app = create_app()

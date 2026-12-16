"""FastAPI backend — all endpoints over a private index copy, with a mocked LLM and TTS."""
from __future__ import annotations

import base64
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.services import Services
from conftest import FakeLLM
from src.config import get_settings
from src.ingestion.uploader import LeafletUploader
from src.rag.engine import PharmaLensEngine
from src.rag.llm import LLMError, LLMQuotaError
from src.rag.memory import ConversationMemory
from src.voice.audio_handler import TRANSCRIPTION_SCHEMA, GeminiTranscriber, SpeechAudio, SpeechToText
from test_uploader import TAMIFLU_TEXT, render_image, text_pdf
from test_voice import wav_bytes

GUARDRAIL_QUERY = "عندي صداع شديد ودوخة آخد دواء إيه؟"
FAKE_MP3 = b"ID3\x04fake-mp3-bytes"
FAKE_WAV = b"RIFF\x24\x00\x00\x00WAVEfmt fake-wav-bytes"


class ScriptedLLM(FakeLLM):
    """One fake LLM for every service: transcription replies for STT, grounded answers for RAG."""

    def __init__(self) -> None:
        super().__init__(self._reply)
        self.reset()

    def reset(self) -> None:
        self.calls = []
        self.transcript = "What are the main side effects of Augmentin?"
        self.fail_with: Exception | None = None
        self.fail_answer_with: Exception | None = None  # fails only answer generation, not transcription

    def _reply(self, system: str, parts: list, schema: dict[str, Any]) -> dict[str, Any]:
        if self.fail_with is not None:
            raise self.fail_with
        if schema is TRANSCRIPTION_SCHEMA:
            return {"transcript": self.transcript, "language": "en", "no_speech": not self.transcript}
        if self.fail_answer_with is not None:
            raise self.fail_answer_with
        return {"found": True, "answer": "**Answer** from the leaflet [S1].", "used_sources": ["S1"]}


class FakeTTS:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []
        self.audio: bytes | None = FAKE_MP3
        self.engine = "edge-tts"
        self.mime = "audio/mpeg"
        self.offline = None

    def synthesize_audio(self, text: str, language: str | None = None) -> SpeechAudio | None:
        self.calls.append((text, language))
        if not self.audio:
            return None
        return SpeechAudio(self.audio, self.engine, "fake-voice", text, self.mime)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def llm() -> ScriptedLLM:
    return ScriptedLLM()


@pytest.fixture(scope="module")
def tts() -> FakeTTS:
    return FakeTTS()


@pytest.fixture(scope="module")
def services(isolated_index, llm: ScriptedLLM, tts: FakeTTS) -> Services:
    engine = PharmaLensEngine(index=isolated_index, llm=llm, memory=ConversationMemory(5))
    return Services(
        engine=engine,
        uploader=LeafletUploader(isolated_index, llm=llm, uploads_dir=isolated_index.uploads_dir),
        stt=SpeechToText(GeminiTranscriber(llm)),
        tts=tts,  # type: ignore[arg-type]
        settings=get_settings(),
        llm=llm,
    )


@pytest.fixture(scope="module")
def factory_calls() -> list[int]:
    return []


@pytest.fixture(scope="module")
def client(services: Services, factory_calls: list[int]) -> Iterator[TestClient]:
    def factory() -> Services:
        factory_calls.append(1)
        return services

    with TestClient(create_app(factory)) as c:  # the context manager runs the lifespan handler
        yield c


@pytest.fixture(autouse=True)
def _reset_fakes(llm: ScriptedLLM, tts: FakeTTS) -> None:
    llm.reset()
    tts.calls.clear()
    tts.audio = FAKE_MP3
    tts.engine = "edge-tts"
    tts.mime = "audio/mpeg"


def assert_friendly_error(resp: Any, status: int, code: str) -> dict[str, Any]:
    assert resp.status_code == status
    body = resp.json()
    assert body["error"] == code
    assert body["message"] and body["message_ar"]
    assert "Traceback" not in resp.text and "File \"" not in resp.text
    return body


# ----------------------------------------------------------------------------- lifespan, /health, /drugs

def test_services_are_loaded_once_at_startup(client: TestClient, factory_calls: list[int]) -> None:
    for _ in range(3):
        assert client.get("/health").status_code == 200
    assert factory_calls == [1]


def test_health_reports_index_and_model(client: TestClient, isolated_index) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["drugs_indexed"] == len(isolated_index.drugs()) >= 50
    assert body["total_chunks"] == len(isolated_index.chunks) > 1000
    assert body["model"] == "fake-llm" and body["llm_configured"] is True
    settings = get_settings()
    assert body["provider"] == settings.llm_provider and body["model_label"].endswith("fake-llm (llama.cpp)" if
        settings.llm_provider == "llamacpp" else ")")
    assert body["stt_engine"] == "gemini" and body["offline_tts"] is False
    assert body["llm_reachable"] is None and body["ocr_engine"] == "fake-llm (cloud vision)"
    assert body["embedding_model"]
    assert body["source_types"]["openFDA"] > 1000


def test_drugs_lists_every_drug_with_bilingual_brands(client: TestClient, isolated_index) -> None:
    body = client.get("/drugs").json()
    assert body["count"] == body["total"] == len(isolated_index.drugs()) == len(body["drugs"])
    by_key = {d["drug_generic"]: d for d in body["drugs"]}
    paracetamol = by_key["acetaminophen"]
    assert "Panadol" in paracetamol["brand_names_en"] and "بانادول" in paracetamol["brand_names_ar"]
    assert paracetamol["source_type"] == "openFDA" and paracetamol["chunks"] > 0
    assert all(not any("\u0600" <= ch <= "\u06ff" for b in d["brand_names_en"] for ch in b) for d in body["drugs"])


@pytest.mark.parametrize("q,expected", [
    ("بروفين", "ibuprofen"),
    ("panadol", "acetaminophen"),
    ("Concor", "bisoprolol"),
    ("metfor", "metformin"),
])
def test_drugs_search_arabic_and_english(client: TestClient, q: str, expected: str) -> None:
    body = client.get("/drugs", params={"q": q}).json()
    assert expected in {d["drug_generic"] for d in body["drugs"]}
    assert body["count"] < body["total"]


def test_drugs_search_without_match(client: TestClient) -> None:
    assert client.get("/drugs", params={"q": "zzqqxx"}).json()["count"] == 0


# ----------------------------------------------------------------------------- /chat

def test_chat_english_grounded_answer(client: TestClient, llm: ScriptedLLM, tts: FakeTTS) -> None:
    resp = client.post("/chat", json={"query": "What are the main side effects of Augmentin?", "session_id": "t1"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["intent"] == "leaflet_query" and body["language"] == "en" and body["found"] is True
    assert body["detected_drugs"] == ["amoxicillin_clavulanate"]
    assert body["answer"] == "**Answer** from the leaflet [S1]."
    cite = body["citations"][0]
    assert cite["source_id"] == "S1" and cite["drug_generic"] == "amoxicillin_clavulanate"
    assert cite["source_type"] == "openFDA" and cite["section_label"] and cite["excerpt"]
    assert body["audio_mp3_b64"] is None and tts.calls == []  # audio is opt-in on /chat
    assert body["latency_ms"] >= body["timings_ms"]["rag"] >= 0
    assert body["session_id"] == "t1" and len(llm.calls) == 1


def test_chat_arabic_brand_with_audio(client: TestClient, tts: FakeTTS) -> None:
    body = client.post("/chat", json={"query": "هل كتافلام آمن أثناء الحمل؟", "session_id": "t2",
                                      "include_audio": True}).json()
    assert body["language"] == "ar" and body["detected_drugs"] == ["diclofenac"]
    assert base64.b64decode(body["audio_mp3_b64"]) == FAKE_MP3 and body["tts_engine"] == "edge-tts"
    assert tts.calls == [(body["answer"], "ar")]
    assert "tts" in body["timings_ms"]


def test_chat_multi_drug_interaction(client: TestClient) -> None:
    body = client.post("/chat", json={"query": "ينفع آخد بروفين مع كونكور؟", "session_id": "t3"}).json()
    assert body["intent"] == "interaction_query"
    assert set(body["detected_drugs"]) == {"ibuprofen", "bisoprolol"}


def test_chat_guardrail_uses_no_llm_quota(client: TestClient, llm: ScriptedLLM) -> None:
    llm.fail_with = LLMQuotaError("would be 429 if called")
    resp = client.post("/chat", json={"query": GUARDRAIL_QUERY, "session_id": "t4"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["intent"] == "unsafe_diagnosis" and body["language"] == "ar"
    assert body["found"] is False and body["citations"] == [] and body["detected_drugs"] == []
    assert "لا أستطيع" in body["answer"]
    assert llm.calls == []


def test_chat_follow_up_uses_session_memory(client: TestClient) -> None:
    client.post("/chat", json={"query": "What is the dose of Panadol?", "session_id": "mem"})
    body = client.post("/chat", json={"query": "Is it safe in pregnancy?", "session_id": "mem"}).json()
    assert body["detected_drugs"] == ["acetaminophen"] and body["carried_over"] is True
    other = client.post("/chat", json={"query": "Is it safe in pregnancy?", "session_id": "other"}).json()
    assert other["detected_drugs"] == []


def test_chat_quota_exhausted_returns_429(client: TestClient, llm: ScriptedLLM) -> None:
    llm.fail_with = LLMQuotaError("429 RESOURCE_EXHAUSTED: generate_content_free_tier_requests per day")
    resp = client.post("/chat", json={"query": "What is the dose of Panadol?", "session_id": "q"})
    body = assert_friendly_error(resp, 429, "quota_exhausted")
    assert "quota" in body["message"].lower() and "RESOURCE_EXHAUSTED" not in resp.text


def test_chat_llm_outage_returns_503(client: TestClient, llm: ScriptedLLM) -> None:
    llm.fail_with = LLMError("Gemini request failed: 503 UNAVAILABLE")
    resp = client.post("/chat", json={"query": "What is the dose of Panadol?", "session_id": "o"})
    assert_friendly_error(resp, 503, "llm_unavailable")


def test_chat_tts_failure_still_returns_the_answer(client: TestClient, tts: FakeTTS) -> None:
    tts.audio = None
    resp = client.post("/chat", json={"query": "How should I store Lantus?", "include_audio": True})
    assert resp.status_code == 200 and resp.json()["audio_mp3_b64"] is None and resp.json()["answer"]


@pytest.mark.parametrize("payload", [{"query": "   "}, {"query": ""}, {}, {"query": "x" * 2001},
                                     {"query": "ok", "session_id": ""}])
def test_chat_validation(client: TestClient, payload: dict[str, Any]) -> None:
    assert client.post("/chat", json=payload).status_code == 422


# ----------------------------------------------------------------------------- /voice-chat

def test_voice_chat_full_pipeline(client: TestClient, llm: ScriptedLLM, tts: FakeTTS) -> None:
    resp = client.post("/voice-chat", files={"audio": ("question.wav", wav_bytes(), "audio/wav")},
                       data={"session_id": "v1"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["transcript"] == "What are the main side effects of Augmentin?"
    assert body["transcript_language"] == "en" and body["language"] == "en"
    assert body["detected_drugs"] == ["amoxicillin_clavulanate"] and body["citations"]
    assert base64.b64decode(body["audio_mp3_b64"]) == FAKE_MP3  # audio is on by default for voice
    assert set(body["timings_ms"]) == {"stt", "rag", "tts"}
    assert body["latency_ms"] >= body["timings_ms"]["stt"]
    assert llm.calls[0]["schema"] is TRANSCRIPTION_SCHEMA and len(llm.calls) == 2
    assert tts.calls[-1][1] == "en"


def test_voice_chat_arabic_guardrail_and_no_audio(client: TestClient, llm: ScriptedLLM, tts: FakeTTS) -> None:
    llm.transcript = GUARDRAIL_QUERY
    webm = b"\x1a\x45\xdf\xa3" + b"\x00" * 4000
    resp = client.post("/voice-chat", files={"audio": ("q.webm", webm, "audio/webm")},
                       data={"session_id": "v2", "include_audio": "false"})
    body = resp.json()
    assert resp.status_code == 200
    assert body["transcript"] == GUARDRAIL_QUERY and body["language"] == "ar"
    assert body["intent"] == "unsafe_diagnosis" and body["audio_mp3_b64"] is None and tts.calls == []
    assert len(llm.calls) == 1  # only the transcription used the LLM


@pytest.mark.parametrize("error,status,code", [
    (LLMError("503 UNAVAILABLE: high demand"), 503, "llm_unavailable"),
    (LLMQuotaError("per day"), 429, "quota_exhausted"),
])
def test_voice_chat_keeps_the_transcript_when_answering_fails(client: TestClient, llm: ScriptedLLM, error: Exception,
                                                              status: int, code: str) -> None:
    llm.transcript = "ينفع آخد بروفين مع كونكور؟"
    llm.fail_answer_with = error
    resp = client.post("/voice-chat", files={"audio": ("q.wav", wav_bytes(), "audio/wav")})
    body = assert_friendly_error(resp, status, code)
    assert body["transcript"] == "ينفع آخد بروفين مع كونكور؟"   # the UI can retry it as text, no re-recording


def test_errors_without_transcript_omit_the_field(client: TestClient, llm: ScriptedLLM) -> None:
    llm.fail_with = LLMQuotaError("per day")
    assert "transcript" not in client.post("/chat", json={"query": "Panadol dose?"}).json()


def test_voice_chat_quota_returns_429(client: TestClient, llm: ScriptedLLM) -> None:
    llm.fail_with = LLMQuotaError("per day")
    resp = client.post("/voice-chat", files={"audio": ("q.wav", wav_bytes(), "audio/wav")})
    assert_friendly_error(resp, 429, "quota_exhausted")


@pytest.mark.parametrize("filename,data,content_type", [
    ("q.wav", b"", "audio/wav"),
    ("notes.txt", b"definitely not audio", "text/plain"),
])
def test_voice_chat_rejects_bad_audio(client: TestClient, llm: ScriptedLLM, filename: str, data: bytes,
                                      content_type: str) -> None:
    resp = client.post("/voice-chat", files={"audio": (filename, data, content_type)})
    assert_friendly_error(resp, 400, "bad_audio")
    assert llm.calls == []


def test_voice_chat_no_speech(client: TestClient, llm: ScriptedLLM) -> None:
    llm.transcript = ""
    resp = client.post("/voice-chat", files={"audio": ("q.wav", wav_bytes(), "audio/wav")})
    assert "no speech" in assert_friendly_error(resp, 400, "bad_audio")["message"]


@pytest.mark.parametrize("filename,data,content_type,detail_en,detail_ar", [
    ("q.wav", wav_bytes(seconds=0.25), "audio/wav", "too short", "قصير جدًا"),
    ("q.wav", wav_bytes(seconds=2.0, amplitude=0.0), "audio/wav", "no sound", "لم يُلتقط أي صوت"),
    ("q.webm", b"\x1a\x45\xdf\xa3" + b"\x00" * 200, "audio/webm", "too short", "قصير جدًا"),
    ("q.ogg", b"OggS" + b"\x00" * 200, "audio/ogg", "too short", "قصير جدًا"),
])
def test_voice_chat_rejects_short_or_silent_recordings_in_both_languages(
        client: TestClient, llm: ScriptedLLM, filename: str, data: bytes, content_type: str, detail_en: str,
        detail_ar: str) -> None:
    body = assert_friendly_error(client.post("/voice-chat", files={"audio": (filename, data, content_type)}),
                                 400, "bad_audio")
    assert detail_en in body["message"] and detail_ar in body["message_ar"]
    assert "transcript" not in body and llm.calls == []  # no Gemini quota is spent on unusable audio


@pytest.mark.parametrize("filename,data,content_type", [
    ("question.wav", wav_bytes(), "audio/wav"),                                  # what the web app records
    ("question.mp3", b"ID3\x04" + b"\x00" * 4000, "audio/mpeg"),
    ("question.ogg", b"OggS" + b"\x00" * 4000, "audio/ogg; codecs=opus"),
    ("blob", b"\x1a\x45\xdf\xa3" + b"\x00" * 4000, "audio/webm;codecs=opus"),
])
def test_voice_chat_accepts_every_supported_format(client: TestClient, llm: ScriptedLLM, filename: str, data: bytes,
                                                   content_type: str) -> None:
    resp = client.post("/voice-chat", files={"audio": (filename, data, content_type)}, data={"include_audio": "false"})
    assert resp.status_code == 200 and resp.json()["transcript"]
    expected = {"question.wav": "audio/wav", "question.mp3": "audio/mp3", "question.ogg": "audio/ogg"}
    assert llm.calls[0]["parts"][0].mime_type == expected.get(filename, "audio/webm")


def test_voice_chat_reports_the_fallback_tts_engine(client: TestClient, tts: FakeTTS) -> None:
    tts.engine = "gtts"
    body = client.post("/voice-chat", files={"audio": ("q.wav", wav_bytes(), "audio/wav")}).json()
    assert body["tts_engine"] == "gtts" and base64.b64decode(body["audio_mp3_b64"]) == FAKE_MP3


def test_voice_chat_requires_a_file(client: TestClient) -> None:
    assert client.post("/voice-chat", data={"session_id": "x"}).status_code == 422


# ----------------------------------------------------------------------------- /tts

def test_tts_endpoint_returns_mp3_without_using_gemini(client: TestClient, llm: ScriptedLLM, tts: FakeTTS) -> None:
    resp = client.post("/tts", json={"text": "**Diarrhea** is common [S1].", "language": "en"})
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/mpeg" and resp.headers["x-tts-engine"] == "edge-tts"
    assert resp.content == FAKE_MP3
    assert tts.calls == [("**Diarrhea** is common [S1].", "en")] and llm.calls == []


def test_tts_endpoint_detects_language_when_omitted(client: TestClient, tts: FakeTTS) -> None:
    assert client.post("/tts", json={"text": "هل كتافلام آمن؟"}).status_code == 200
    assert tts.calls == [("هل كتافلام آمن؟", None)]


def test_tts_endpoint_unavailable_returns_503(client: TestClient, tts: FakeTTS) -> None:
    tts.audio = None
    assert_friendly_error(client.post("/tts", json={"text": "Hello"}), 503, "tts_unavailable")


@pytest.mark.parametrize("payload", [{"text": "  "}, {}, {"text": "x" * 6001}, {"text": "hi", "language": "fr"}])
def test_tts_endpoint_validation(client: TestClient, payload: dict[str, Any]) -> None:
    assert client.post("/tts", json=payload).status_code == 422


# ----------------------------------------------------------------------------- /upload-leaflet

def test_upload_pdf_then_duplicate_is_skipped(client: TestClient, isolated_index) -> None:
    health = client.get("/health").json()
    before, uploads_before = health["total_chunks"], health["source_types"].get("user_upload", 0)
    pdf = text_pdf(TAMIFLU_TEXT)
    resp = client.post("/upload-leaflet", files={"file": ("tamiflu.pdf", pdf, "application/pdf")})
    assert resp.status_code == 200
    up = resp.json()
    assert up["drug_generic"] == "oseltamivir" and up["display_name"] == "Tamiflu"
    assert up["source_type"] == "user_upload" and up["duplicate_skipped"] is False and up["is_new_drug"] is True
    assert len(up["sections_extracted"]) == 8 and up["chunks_added"] > 0
    assert "Tamiflu" in up["brand_names"] and up["method"] == "pdf_text"
    assert up["total_chunks"] == before + up["chunks_added"] == client.get("/health").json()["total_chunks"]

    listed = client.get("/drugs", params={"q": "tamiflu"}).json()["drugs"]
    assert [d["source_type"] for d in listed] == ["user_upload"]
    assert client.get("/health").json()["source_types"]["user_upload"] == uploads_before + up["chunks_added"]

    chat = client.post("/chat", json={"query": "What is the Tamiflu dose for adults?"}).json()
    assert chat["detected_drugs"] == ["oseltamivir"] and chat["citations"][0]["source_type"] == "user_upload"

    again = client.post("/upload-leaflet", files={"file": ("tamiflu_copy.pdf", pdf, "application/pdf")}).json()
    assert again["duplicate_skipped"] is True and again["chunks_added"] == 0
    assert again["drug_generic"] == "oseltamivir"
    assert client.get("/health").json()["total_chunks"] == up["total_chunks"]


def test_upload_with_drug_name_hint(client: TestClient, isolated_index) -> None:
    text = TAMIFLU_TEXT.replace("TAMIFLU", "ZANAVIR").replace("oseltamivir", "zanamivirol").replace("75 mg", "20 mg")
    resp = client.post("/upload-leaflet", files={"file": ("zanavir.pdf", text_pdf(text), "application/pdf")},
                       data={"drug_name": "Zanavir Forte"})
    assert resp.status_code == 200
    up = resp.json()
    assert up["drug_generic"] == "zanamivirol" and up["display_name"] == "Zanavir Forte"
    assert {"Zanavir Forte", "Zanavir"} <= set(up["brand_names"])  # the printed name is kept as an alias
    assert isolated_index.resolver.resolve("Zanavir Forte") == isolated_index.resolver.resolve("Zanavir") == "zanamivirol"


def test_upload_unsupported_type_returns_415(client: TestClient) -> None:
    resp = client.post("/upload-leaflet", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert_friendly_error(resp, 415, "unsupported_media_type")


@pytest.mark.parametrize("filename,data", [("broken.png", b"not really a png"), ("empty.pdf", b"")])
def test_upload_corrupt_files_return_400(client: TestClient, filename: str, data: bytes) -> None:
    assert_friendly_error(client.post("/upload-leaflet", files={"file": (filename, data)}), 400, "bad_upload")


@pytest.mark.parametrize("filename,data,detail_ar", [
    ("photo.png", b"\x01\x02\x03\x04\x05", "الصورة تالفة"),
    ("scan.jpg", b"\xff\xd8 truncated", "الصورة تالفة"),
    ("leaflet.pdf", b"%PDF-1.7 broken", "ملف PDF تالف"),
    ("empty.pdf", b"", "الملف فارغ"),
])
def test_upload_errors_are_bilingual_and_hide_internals(client: TestClient, filename: str, data: bytes,
                                                         detail_ar: str) -> None:
    body = assert_friendly_error(client.post("/upload-leaflet", files={"file": (filename, data)}), 400, "bad_upload")
    assert detail_ar in body["message_ar"]
    for leak in ("BytesIO", "0x0", "object at", "Traceback", "fitz", "pymupdf", "FileDataError"):
        assert leak not in body["message"] and leak not in body["message_ar"]


def test_upload_photo_when_quota_is_exhausted_returns_429(client: TestClient, llm: ScriptedLLM) -> None:
    llm.fail_with = LLMQuotaError("per day")
    png = render_image(["DUSPATALIN 135 mg", "Mebeverine"], size=(600, 200))
    resp = client.post("/upload-leaflet", files={"file": ("photo.png", png, "image/png")})
    assert_friendly_error(resp, 429, "quota_exhausted")


# ----------------------------------------------------------------------------- error hygiene

def test_unexpected_errors_never_leak_tracebacks(services: Services, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_: Any, **__: Any) -> None:
        raise RuntimeError("secret internal detail at C:\\path\\engine.py")

    with TestClient(create_app(lambda: services), raise_server_exceptions=False) as c:
        monkeypatch.setattr(services.engine, "ask", boom)
        resp = c.post("/chat", json={"query": "What is the dose of Panadol?"})
    assert_friendly_error(resp, 500, "internal_error")
    assert "secret" not in resp.text and "engine.py" not in resp.text


def test_offline_voice_is_returned_as_wav_with_its_mime_type(client: TestClient, tts: FakeTTS) -> None:
    tts.audio, tts.engine, tts.mime = FAKE_WAV, "windows-sapi", "audio/wav"
    body = client.post("/chat", json={"query": "What is the dose of Panadol?", "include_audio": True}).json()
    assert body["tts_engine"] == "windows-sapi" and body["audio_mime"] == "audio/wav"
    assert base64.b64decode(body["audio_mp3_b64"]) == FAKE_WAV

    resp = client.post("/tts", json={"text": "Panadol dose.", "language": "en"})
    assert resp.status_code == 200 and resp.headers["content-type"] == "audio/wav"
    assert resp.headers["X-TTS-Engine"] == "windows-sapi" and resp.content == FAKE_WAV


def test_chat_reports_mp3_mime_for_online_voices(client: TestClient) -> None:
    body = client.post("/chat", json={"query": "What is the dose of Panadol?", "include_audio": True}).json()
    assert body["audio_mime"] == "audio/mpeg" and body["tts_engine"] == "edge-tts"


def test_local_model_down_returns_friendly_503(client: TestClient, llm: ScriptedLLM) -> None:
    from src.rag.llamacpp_client import not_running_message
    from src.rag.llm import LLMUnavailableError

    llm.fail_with = LLMUnavailableError(not_running_message("http://127.0.0.1:11434"))
    body = assert_friendly_error(client.post("/chat", json={"query": "What is the dose of Panadol?"}), 503,
                                 "llm_unavailable")
    assert "run.bat" in body["message"] and "run.bat" in body["message_ar"]
    assert "11434" not in body["message"]  # internal URLs stay in the server log

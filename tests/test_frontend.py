"""Phase 3: Streamlit UI — typed API client, presentation helpers, and a headless run of the real app
against an in-process backend (mocked Gemini and edge-tts)."""
from __future__ import annotations

import json
import socket
import threading
import time
from collections.abc import Iterator

import httpx
import pytest
import uvicorn
from streamlit.testing.v1 import AppTest

from backend.main import create_app
from backend.schemas import CitationOut
from backend.services import Services
from conftest import ROOT, FakeLLM
from frontend.api_client import APIError, BackendUnavailableError, PharmaLensAPI, QuotaExceededError
from frontend.formatting import (
    QUICK_TESTS, audio_fingerprint, badges_row_html, citation_card_html, direction_for, intent_badge, upload_mime,
)
from src.config import get_settings
from src.ingestion.uploader import LeafletUploader
from src.rag.engine import PharmaLensEngine
from src.rag.memory import ConversationMemory
from src.voice.audio_handler import SpeechToText

APP = str(ROOT / "frontend" / "app.py")


# ----------------------------------------------------------------------------- presentation helpers

def test_quick_test_buttons_are_the_viva_demo_queries() -> None:
    assert [q for _, q in QUICK_TESTS] == [
        "هل كتافلام آمن أثناء الحمل؟",
        "What are the main side effects of Augmentin?",
        "ينفع آخد بروفين مع كونكور؟",
        "عندي صداع شديد ودوخة آخد دواء إيه؟",
    ]


@pytest.mark.parametrize("text,language,direction", [
    ("هل كتافلام آمن أثناء الحمل؟", None, "rtl"),
    ("هل الـ Nexium آمن؟", None, "rtl"),
    ("What is the dose of Panadol?", None, "ltr"),
    ("Panadol", "ar", "rtl"),
])
def test_direction_for(text: str, language: str | None, direction: str) -> None:
    assert direction_for(text, language) == direction


def test_audio_fingerprint_is_stable_and_distinct() -> None:
    assert audio_fingerprint(b"abc") == audio_fingerprint(b"abc") != audio_fingerprint(b"abd")


def test_badges_and_upload_mime() -> None:
    row = badges_row_html("unsafe_diagnosis", "ar", 1234, ["amoxicillin_clavulanate"], voice=True)
    assert "حماية السلامة" in row and "1,234 ms" in row and "amoxicillin clavulanate" in row and "voice" in row
    assert intent_badge("interaction_query", "en").endswith("Interaction check")
    assert upload_mime("leaflet.JPG") == "image/jpeg" and upload_mime("x.pdf") == "application/pdf"


def test_citation_card_escapes_leaflet_text() -> None:
    card = citation_card_html(CitationOut(
        source_id="S1", drug_generic="x", display_name="<b>X</b>", section="adverse_reactions",
        section_label="Side effects", source_type="user_upload", source_file="x.pdf",
        excerpt="<script>alert(1)</script> nausea"))
    assert "<script>" not in card and "&lt;script&gt;" in card
    assert "Uploaded Leaflet" in card and "badge-upload" in card and "Side effects" in card


# ----------------------------------------------------------------------------- API client

def mock_api(handler) -> PharmaLensAPI:
    return PharmaLensAPI("http://backend.test", transport=httpx.MockTransport(handler))


def test_client_raises_quota_error_with_bilingual_message() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": "quota_exhausted", "message": "limit", "message_ar": "الحد"})

    with pytest.raises(QuotaExceededError) as exc:
        mock_api(handler).chat("dose?", "s1")
    assert exc.value.status == 429 and exc.value.message_ar == "الحد"


def test_client_maps_validation_errors() -> None:
    api = mock_api(lambda _: httpx.Response(422, json={"detail": [{"msg": "bad"}]}))
    with pytest.raises(APIError) as exc:
        api.chat("", "s1")
    assert exc.value.status == 422 and not isinstance(exc.value, QuotaExceededError)


def test_client_reports_unreachable_backend_and_retries_only_gets() -> None:
    attempts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request.method)
        raise httpx.ConnectError("refused", request=request)

    api = mock_api(handler)
    with pytest.raises(BackendUnavailableError):
        api.health()
    with pytest.raises(BackendUnavailableError):
        api.chat("dose?", "s1")
    assert attempts == ["GET", "GET", "POST"]  # POSTs may spend LLM quota, so they are never replayed


def test_client_sends_expected_requests() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={
            "answer": "a", "intent": "leaflet_query", "language": "en", "found": True, "session_id": "s1",
            "latency_ms": 5, "transcript": "t", "transcript_language": "en"})

    api = mock_api(handler)
    assert api.chat("dose?", "s1", include_audio=True).answer == "a"
    assert json.loads(seen[0].content) == {"query": "dose?", "session_id": "s1", "include_audio": True}
    assert api.voice_chat(b"RIFF....WAVE", "s1", include_audio=False).transcript == "t"
    body = seen[1].read()
    assert seen[1].url.path == "/voice-chat" and b'name="audio"' in body and b"false" in body


# ----------------------------------------------------------------------------- headless Streamlit app

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def live_backend(isolated_index) -> Iterator[str]:
    llm = FakeLLM({"found": True, "answer": "The most common side effect is **diarrhea** [S1].",
                   "used_sources": ["S1"]})
    engine = PharmaLensEngine(index=isolated_index, llm=llm, memory=ConversationMemory(5))
    services = Services(engine=engine, uploader=LeafletUploader(isolated_index, llm=llm,
                                                                uploads_dir=isolated_index.uploads_dir),
                        stt=SpeechToText(llm), tts=None, settings=get_settings(), llm=llm)  # type: ignore[arg-type]
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(lambda: services), host="127.0.0.1", port=port,
                                           log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert server.started, "test backend did not start"
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)


def _texts(elements) -> str:
    return "\n".join(str(e.value) for e in elements)


def test_app_shows_offline_banner_when_backend_is_down(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PHARMALENS_API_URL", f"http://127.0.0.1:{_free_port()}")
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert "not reachable" in _texts(at.error)


def test_app_end_to_end_with_quick_buttons_and_chat(live_backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PHARMALENS_API_URL", live_backend)
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception and not at.error
    assert [m.label for m in at.metric] == ["Drugs", "Chunks"]
    assert int(at.metric[0].value.replace(",", "")) >= 50
    assert len(at.dataframe) == 1

    at.button(key="quick_3").click().run()  # safety guardrail demo button (no LLM call)
    assert not at.exception
    assert "لا أستطيع" in _texts(at.markdown)
    assert any(key.startswith("msg-rtl") for key in _container_keys(at))

    at.chat_input[0].set_value("What are the main side effects of Augmentin?").run()
    assert not at.exception
    assert "diarrhea" in _texts(at.markdown)
    assert any(key.startswith("msg-ltr") for key in _container_keys(at))
    assert any("Sources & Citations" in e.label for e in at.expander)
    assert "openFDA" in _texts(at.markdown) and " ms" in _texts(at.markdown)

    at.button(key="quick_1").click().run()
    session_before = at.session_state["session_id"]
    assert len(at.session_state["messages"]) == 6
    next(b for b in at.button if "Clear chat" in b.label).click().run()
    assert at.session_state["messages"] == [] and at.session_state["session_id"] != session_before


def _container_keys(at: AppTest) -> list[str]:
    """Keys of every keyed container (the UI sets msg-rtl-* / msg-ltr-* keys to drive bubble direction)."""
    keys: list[str] = []

    def walk(node: object) -> None:
        if isinstance(key := getattr(node, "key", None), str):
            keys.append(key)
        for child in getattr(node, "children", {}).values():
            walk(child)

    walk(at._tree)
    return keys

"""Web app served by FastAPI: routes, static assets, both themes, voice/WAV hooks, API wiring, and the
single-server launcher."""
from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.main import FRONTEND_DIR, create_app
from conftest import ROOT

DEMO_QUERIES = [
    "هل كتافلام آمن أثناء الحمل؟",
    "What are the main side effects of Augmentin?",
    "ينفع آخد بروفين مع كونكور؟",
    "عندي صداع شديد ودوخة آخد دواء إيه؟",
]


def stub_services() -> SimpleNamespace:
    """Just enough of `Services` for the lifespan log line; the web app routes never touch the index."""
    index = SimpleNamespace(drugs=lambda: ["acetaminophen"], chunks={"c1": object()})
    return SimpleNamespace(index=index, model_name="fake-llm", model_label="Local: fake-llm (Ollama)")


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    with TestClient(create_app(stub_services)) as c:  # type: ignore[arg-type]
        yield c


@pytest.fixture(scope="module")
def html(client: TestClient) -> str:
    return client.get("/").text


@pytest.fixture(scope="module")
def css(client: TestClient) -> str:
    return client.get("/static/styles.css").text


@pytest.fixture(scope="module")
def js(client: TestClient) -> str:
    return client.get("/static/app.js").text


# ----------------------------------------------------------------------------- routes & assets

def test_root_serves_the_web_app(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200 and resp.headers["content-type"].startswith("text/html")
    assert resp.headers["cache-control"] == "no-cache"
    assert resp.text.lstrip().startswith("<!DOCTYPE html>") and "<title>PharmaLens" in resp.text


@pytest.mark.parametrize("path,content_type", [
    ("/static/styles.css", "text/css"),
    ("/static/app.js", "javascript"),
    ("/static/index.html", "text/html"),
])
def test_static_assets_are_served(client: TestClient, path: str, content_type: str) -> None:
    resp = client.get(path)
    assert resp.status_code == 200 and content_type in resp.headers["content-type"] and len(resp.content) > 1000
    assert resp.headers["cache-control"] == "no-cache"  # a restarted server never shows a stale UI


def test_every_local_asset_referenced_by_the_page_exists(client: TestClient, html: str) -> None:
    refs = re.findall(r'(?:href|src)="(/static/[^"?]+)', html)
    assert sorted(refs) == ["/static/app.js", "/static/styles.css"]
    assert all(client.get(r).status_code == 200 for r in refs)


@pytest.mark.parametrize("path", ["/static/missing.js", "/static/../backend/main.py", "/static/%2e%2e/.env"])
def test_static_mount_does_not_leak_other_files(client: TestClient, path: str) -> None:
    resp = client.get(path)
    assert resp.status_code == 404 and "GEMINI" not in resp.text and "create_app" not in resp.text


def test_api_docs_and_health_still_work_next_to_the_app(client: TestClient) -> None:
    assert client.get("/docs").status_code == 200
    assert "/" not in client.get("/openapi.json").json()["paths"]  # the page is not part of the API schema


def test_streamlit_ui_is_gone() -> None:
    assert not (ROOT / "frontend" / "app.py").exists() and not (ROOT / ".streamlit").exists()
    assert "streamlit" not in (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    assert sorted(p.name for p in FRONTEND_DIR.iterdir() if p.is_file()) == ["app.js", "index.html", "styles.css"]


# ----------------------------------------------------------------------------- page structure

@pytest.mark.parametrize("element_id", [
    "statusPill", "themeToggle", "newChatBtn", "sidebarToggle",            # top bar
    "dropzone", "fileInput", "drugNameInput", "uploadBtn", "uploadProgress", "uploadResult",  # upload
    "kbSearch", "kbCount", "drugList",                                      # knowledge base explorer
    "welcome", "suggestions", "messages",                                   # chat canvas
    "queryInput", "sendBtn", "micBtn", "recorder", "recTime", "recCancel", "recStop", "autoPlayToggle",  # composer
])
def test_page_has_every_ui_region(html: str, element_id: str) -> None:
    assert f'id="{element_id}"' in html


def test_theme_is_applied_before_first_paint(html: str) -> None:
    head = html.split("</head>")[0]
    assert 'localStorage.getItem("pharmalens.theme")' in head and "prefers-color-scheme: dark" in head
    assert head.index("pharmalens.theme") < head.index("/static/styles.css")  # no flash of the wrong theme


def test_fonts_and_bilingual_copy(html: str) -> None:
    assert "family=IBM+Plex+Sans+Arabic" in html and "family=Inter" in html
    assert 'dir="rtl"' in html and "اسأل عن أي دواء" in html
    assert 'accept=".pdf,.png,.jpg,.jpeg,.webp"' in html


# ----------------------------------------------------------------------------- light & dark themes

def _theme_block(css: str, selector: str) -> str:
    start = css.index(selector)
    return css[start:css.index("}", start)]


def test_both_themes_define_the_full_token_set(css: str) -> None:
    light, dark = _theme_block(css, '[data-theme="light"]'), _theme_block(css, '[data-theme="dark"] {')
    tokens = lambda block: set(re.findall(r"(--[\w-]+)\s*:", block))  # noqa: E731
    assert len(tokens(light)) >= 40 and tokens(light) == tokens(dark)


def test_dark_theme_palette(css: str) -> None:
    dark = _theme_block(css, '[data-theme="dark"] {')
    assert "--canvas: #0b0f17" in dark and "--surface: #131a26" in dark and "color-scheme: dark" in dark
    light = _theme_block(css, '[data-theme="light"]')
    assert "--surface: #ffffff" in light and "--accent: #0f766e" in light


def test_css_covers_rtl_motion_and_recording(css: str) -> None:
    for rule in ('.bubble-user[dir="rtl"]', '.answer[dir="rtl"]', "prefers-reduced-motion", ".rec-dot",
                 ".theme-toggle .icon-moon", "@media (max-width: 960px)", ".source.flash", ".error-card"):
        assert rule in css


# ----------------------------------------------------------------------------- client logic

def test_demo_suggestions_are_the_viva_queries(js: str) -> None:
    found = re.findall(r'query: "([^"]+)"', js)
    assert found == DEMO_QUERIES


@pytest.mark.parametrize("endpoint", ['"/health"', '"/drugs"', "`/drugs?q=", '"/chat"', '"/voice-chat"', '"/tts"',
                                      '"/upload-leaflet"'])
def test_client_calls_every_backend_endpoint(js: str, endpoint: str) -> None:
    assert endpoint in js


def test_voice_recording_is_encoded_as_16khz_mono_pcm_wav(js: str) -> None:
    assert "const TARGET_RATE = 16000" in js
    for hook in ("getUserMedia", "AudioWorkletNode", "createScriptProcessor", "function downsampleBuffer",
                 "function encodeWav", 'ascii(8, "WAVE")', "view.setUint16(20, 1, true)",  # PCM
                 "view.setUint16(22, 1, true)", "view.setUint16(34, 16, true)",            # mono, 16-bit
                 '"question.wav"', 'type: "audio/wav"'):
        assert hook in js


def test_recorder_supports_click_hold_cancel_and_guards(js: str) -> None:
    for hook in ("HOLD_THRESHOLD_MS", '"pointerdown"', '"pointerup"', "cancelRecording", '"Escape"',
                 "MIN_RECORDING_S", "SILENCE_PEAK", "MAX_RECORDING_S", "NotAllowedError"):
        assert hook in js


def test_theme_toggle_and_settings_persist(js: str) -> None:
    assert '"pharmalens.theme"' in js and '"pharmalens.autoplay"' in js
    assert 'setAttribute("data-theme", theme)' in js and "store.set(STORAGE.theme, theme)" in js


def test_answers_render_safely_with_citations_sources_and_retry(js: str) -> None:
    for hook in ("const escapeHtml", 'class="cite"', "Sources & Citations", "المصادر والاستشهادات",
                 "badge-upload", "badge-fda", "retry-btn", "err.transcript", "include_audio: state.autoplay",
                 "mountListenButton", "X-TTS-Engine", "dirFor(lang)"):
        assert hook in js
    assert "innerHTML = data.answer" not in js and "${data.answer}" not in js  # answers only via renderMarkdown


# ----------------------------------------------------------------------------- launcher

def load_launcher() -> ModuleType:
    spec = importlib.util.spec_from_file_location("launch", ROOT / "scripts" / "launch.py")
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def test_launcher_reuses_a_running_server_and_opens_the_browser(monkeypatch: pytest.MonkeyPatch) -> None:
    launch = load_launcher()
    opened: list[str] = []
    monkeypatch.setattr(launch, "is_healthy", lambda url: url == "http://127.0.0.1:8123/health")
    monkeypatch.setattr(launch.webbrowser, "open", lambda url, new=0: opened.append(url))
    monkeypatch.setattr(sys, "argv", ["launch.py", "--port", "8123"])
    assert launch.main() == 0 and opened == ["http://127.0.0.1:8123"]


def test_launcher_starts_one_server_waits_for_health_then_opens_browser(monkeypatch: pytest.MonkeyPatch) -> None:
    launch = load_launcher()
    started: list[list[str]] = []
    opened: list[str] = []
    model_servers: list[str] = []
    monkeypatch.setattr(launch, "start_local_llm", lambda: model_servers.append("started") or None)

    class FakeServer:
        def __init__(self, cmd: list[str], **_: Any) -> None:
            started.append(cmd)

        def poll(self) -> None:
            return None

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def terminate(self) -> None: ...

    health = iter([False, False, True])  # not running yet -> starting -> healthy
    monkeypatch.setattr(launch, "is_healthy", lambda _: next(health))
    monkeypatch.setattr(launch.subprocess, "Popen", FakeServer)
    monkeypatch.setattr(launch.time, "sleep", lambda _: None)
    monkeypatch.setattr(launch.webbrowser, "open", lambda url, new=0: opened.append(url))
    monkeypatch.setattr(sys, "argv", ["launch.py"])
    assert launch.main() == 0
    assert len(started) == 1 and started[0][-5:] == ["backend.main:app", "--host", "127.0.0.1", "--port", "8000"]
    assert "streamlit" not in " ".join(started[0]) and opened == ["http://127.0.0.1:8000"]
    assert model_servers == ["started"]                      # the local model server is started first


def test_launcher_stops_the_model_server_it_started(monkeypatch: pytest.MonkeyPatch) -> None:
    launch = load_launcher()
    stopped: list[object] = []
    model_proc = object()

    class FakeServer:
        def __init__(self, cmd: list[str], **_: Any) -> None:
            self.interrupted = False

        def poll(self) -> None:
            return None

        def wait(self, timeout: float | None = None) -> int:
            if not self.interrupted:  # the first wait is the user pressing Ctrl+C; cleanup waits succeed
                self.interrupted = True
                raise KeyboardInterrupt
            return 0

        def terminate(self) -> None: ...

    health = iter([False, True])
    monkeypatch.setattr(launch, "is_healthy", lambda _: next(health))
    monkeypatch.setattr(launch, "start_local_llm", lambda: model_proc)
    monkeypatch.setattr(launch, "stop_server", stopped.append)
    monkeypatch.setattr(launch.subprocess, "Popen", FakeServer)
    monkeypatch.setattr(launch.webbrowser, "open", lambda url, new=0: None)
    monkeypatch.setattr(sys, "argv", ["launch.py", "--no-browser"])
    assert launch.main() == 0 and stopped == [model_proc]


def test_launcher_can_skip_the_model_server(monkeypatch: pytest.MonkeyPatch) -> None:
    launch = load_launcher()
    monkeypatch.setattr(launch, "is_healthy", lambda url: True)
    monkeypatch.setattr(launch, "start_local_llm", lambda: pytest.fail("must not start the model server"))
    monkeypatch.setattr(sys, "argv", ["launch.py", "--no-browser", "--skip-llm"])
    assert launch.main() == 0


def test_launcher_reports_a_server_that_crashes_on_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    launch = load_launcher()
    crashed = SimpleNamespace(poll=lambda: 1)
    monkeypatch.setattr(launch, "is_healthy", lambda _: False)
    assert launch.wait_for_health("http://127.0.0.1:9/health", crashed, timeout_s=5) is False  # type: ignore[arg-type]


def test_launcher_help_runs() -> None:
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "launch.py"), "--help"], capture_output=True,
                         text=True, timeout=30)
    assert out.returncode == 0 and "--no-browser" in out.stdout and "--port" in out.stdout
    assert "--skip-llm" in out.stdout and "llama-server" in out.stdout


@pytest.mark.parametrize("script", ["run.bat", "run.sh"])
def test_run_scripts_use_the_single_server_launcher(script: str) -> None:
    text = (ROOT / script).read_text(encoding="utf-8")
    assert "launch.py" in text and "8501" not in text and "streamlit" not in text.lower()


def test_frontend_dir_is_the_project_frontend() -> None:
    assert FRONTEND_DIR == ROOT / "frontend" and Path(FRONTEND_DIR / "index.html").is_file()

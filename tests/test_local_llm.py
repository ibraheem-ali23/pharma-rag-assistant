"""Local LLM providers: llama.cpp `llama-server` client (default) and Ollama client over mocked HTTP, the provider
factory, and the launcher helpers that start / check the local model server. `live` tests call the real server."""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

import src.rag.llama_server as llama_server
import src.rag.llamacpp_client as llamacpp_mod
import src.rag.ollama_client as ollama_mod
import src.rag.ollama_service as ollama_service
from src.config import Settings, get_settings
from src.rag.llamacpp_client import LlamaCppClient
from src.rag.llm import LLMError, LLMUnavailableError, MediaPart, accepts_images, create_llm, describe_llm
from src.rag.ollama_client import OllamaClient
from src.rag.prompts import ANSWER_SCHEMA

Handler = Callable[[httpx.Request], httpx.Response]
MODEL = "Qwen2.5-1.5B-Instruct-Q4_K_M"


class Recorder:
    """httpx.MockTransport handler that serves scripted responses and keeps every request."""

    def __init__(self, *responses: httpx.Response | Exception) -> None:
        self.responses = list(responses)
        self.bodies: list[dict[str, Any]] = []
        self.paths: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.paths.append(request.url.path)
        if request.content:
            self.bodies.append(json.loads(request.content))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    for mod in (llamacpp_mod, ollama_mod, llama_server, ollama_service):
        monkeypatch.setattr(mod.time, "sleep", lambda s: None)


# ============================================================================= llama.cpp (default)

def completion(content: str | dict[str, Any], finish: str = "stop") -> httpx.Response:
    text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
    return httpx.Response(200, json={
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 900, "completion_tokens": 80},
        "timings": {"prompt_n": 900, "prompt_ms": 9000.0, "predicted_n": 80, "predicted_ms": 8000.0},
    })


def llama(handler: Handler, **kwargs: Any) -> LlamaCppClient:
    return LlamaCppClient(model=MODEL, transport=httpx.MockTransport(handler), **kwargs)


def test_llamacpp_sends_an_openai_compatible_schema_constrained_request() -> None:
    rec = Recorder(completion({"found": True, "answer": "Dose [S1].", "used_sources": ["S1"]}))
    out = llama(rec).generate_json("SYSTEM", ["question", "sources"], ANSWER_SCHEMA)
    assert out == {"found": True, "answer": "Dose [S1].", "used_sources": ["S1"]}
    body = rec.bodies[0]
    assert rec.paths == ["/v1/chat/completions"]
    assert body["model"] == MODEL and body["stream"] is False and body["temperature"] == 0.1
    assert body["response_format"] == {"type": "json_schema", "json_schema": {"name": "reply", "schema": ANSWER_SCHEMA}}
    assert body["messages"] == [{"role": "system", "content": "SYSTEM"},
                                {"role": "user", "content": "question\n\nsources"}]


def test_llamacpp_records_timings() -> None:
    c = llama(Recorder(completion({"ok": 1})))
    c.generate_json("s", ["q"], {})
    st = c.last_stats
    assert st is not None and (st.prompt_tokens, st.output_tokens, st.prompt_s, st.generate_s) == (900, 80, 9.0, 8.0)
    assert st.tokens_per_s == 10.0 and st.done_reason == "stop"


def test_llamacpp_connection_refused_explains_how_to_start_it() -> None:
    with pytest.raises(LLMUnavailableError, match=r"llama-server\) is not running at http://127\.0\.0\.1:11434.*run\.bat"):
        llama(Recorder(httpx.ConnectError("[WinError 10061]"))).generate_json("s", ["q"], {})


def test_llamacpp_model_loading_is_retried_then_succeeds() -> None:
    loading = httpx.Response(503, json={"error": {"code": 503, "message": "Loading model"}})
    rec = Recorder(loading, completion({"ok": True}))
    assert llama(rec).generate_json("s", ["q"], {}) == {"ok": True} and len(rec.bodies) == 2


def test_llamacpp_still_loading_after_retries_is_unavailable() -> None:
    loading = httpx.Response(503, json={"error": {"message": "Loading model"}})
    with pytest.raises(LLMUnavailableError, match="still loading"):
        llama(Recorder(loading, loading)).generate_json("s", ["q"], {})


def test_llamacpp_truncated_json_is_retried_once() -> None:
    rec = Recorder(completion('{"found": tr', finish="length"), completion({"found": False}))
    assert llama(rec).generate_json("s", ["q"], {}) == {"found": False}


def test_llamacpp_bad_request_is_a_hard_error() -> None:
    rec = Recorder(httpx.Response(400, json={"error": {"message": "invalid grammar"}}))
    with pytest.raises(LLMError, match="HTTP 400") as exc:
        llama(rec).generate_json("s", ["q"], {})
    assert not isinstance(exc.value, LLMUnavailableError) and len(rec.bodies) == 1


def test_llamacpp_timeout_is_unavailable() -> None:
    with pytest.raises(LLMUnavailableError, match="did not answer in time"):
        llama(Recorder(httpx.ReadTimeout("slow"))).generate_json("s", ["q"], {})


def test_llamacpp_rejects_images_and_points_to_local_ocr() -> None:
    with pytest.raises(LLMError, match="local OCR"):
        llama(Recorder()).generate_json("s", [MediaPart(b"\x89PNG", "image/png")], {})
    assert not accepts_images(llama(Recorder()))


def test_llamacpp_health_and_warm_up() -> None:
    rec = Recorder(httpx.Response(200, json={"status": "ok"}), httpx.Response(503, json={"status": "loading"}),
                   completion("H"))
    c = llama(rec)
    assert c.is_running() and not c.is_running()
    assert c.warm_up() >= 0 and rec.bodies[-1]["max_tokens"] == 1
    assert not llama(Recorder(httpx.ConnectError("down"))).is_running()


# ============================================================================= Ollama (optional local provider)

def ollama_reply(content: str | dict[str, Any]) -> httpx.Response:
    text = content if isinstance(content, str) else json.dumps(content)
    return httpx.Response(200, json={"model": "qwen2.5:1.5b", "message": {"content": text}, "done_reason": "stop",
                                     "prompt_eval_count": 812, "prompt_eval_duration": 4_000_000_000,
                                     "eval_count": 96, "eval_duration": 6_000_000_000,
                                     "total_duration": 10_500_000_000})


def ollama(handler: Handler, **kwargs: Any) -> OllamaClient:
    return OllamaClient(model="qwen2.5:1.5b", transport=httpx.MockTransport(handler), **kwargs)


def test_ollama_sends_a_grounded_non_streaming_chat_request() -> None:
    rec = Recorder(ollama_reply({"found": True, "answer": "Dose [S1].", "used_sources": ["S1"]}))
    c = ollama(rec, keep_alive="60m", num_ctx=4096)
    assert c.generate_json("SYSTEM", ["q"], ANSWER_SCHEMA)["found"] is True
    body = rec.bodies[0]
    assert rec.paths == ["/api/chat"] and body["model"] == "qwen2.5:1.5b" and body["stream"] is False
    assert body["format"] == ANSWER_SCHEMA and body["options"]["temperature"] == 0.1
    assert body["options"]["num_ctx"] == 4096 and body["keep_alive"] == "60m"
    assert c.last_stats is not None and c.last_stats.prompt_tokens == 812 and c.last_stats.total_s == 10.5


def test_ollama_errors() -> None:
    with pytest.raises(LLMUnavailableError, match="ollama serve"):
        ollama(Recorder(httpx.ConnectError("refused"))).generate_json("s", ["q"], {})
    with pytest.raises(LLMError, match=r"ollama pull qwen2\.5:1\.5b"):
        ollama(Recorder(httpx.Response(404, json={"error": "not found"}))).generate_json("s", ["q"], {})
    rec = Recorder(httpx.Response(500, text="boom"), ollama_reply({"ok": 1}))
    assert ollama(rec).generate_json("s", ["q"], {}) == {"ok": 1}
    with pytest.raises(LLMError, match="local OCR"):
        ollama(Recorder()).generate_json("s", [MediaPart(b"RIFF", "audio/wav")], {})


def test_ollama_server_helpers() -> None:
    rec = Recorder(httpx.Response(200, json={"version": "0.40.22"}),
                   httpx.Response(200, json={"models": [{"name": "qwen2.5:1.5b"}]}), ollama_reply(""))
    c = ollama(rec)
    assert c.is_running() and c.installed_models() == ["qwen2.5:1.5b"] and c.warm_up() >= 0
    assert rec.bodies[-1] == {"model": "qwen2.5:1.5b", "messages": [], "keep_alive": "60m"}


# ============================================================================= configuration & factory

LOCAL_ENV = ("LLM_PROVIDER", "STT_PROVIDER", "LLAMA_SERVER_URL", "LLAMA_MODEL_PATH", "WHISPER_MODEL", "RAG_TOP_K",
             "OLLAMA_MODEL")


def test_llamacpp_with_qwen_1_5b_is_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in LOCAL_ENV:
        monkeypatch.delenv(name, raising=False)
    s = Settings()
    assert s.llm_provider == "llamacpp" and s.is_local and s.stt_provider == "local" and s.whisper_model == "tiny"
    assert s.llama_server_url == "http://127.0.0.1:11434" and s.top_k == 4 and s.source_chars == 480
    assert s.llama_model_path == get_settings().llama_model_path.parent / f"{MODEL}.gguf"
    assert s.llama_model_path.parent.name == "models" and s.llama_server_bin.parts[-3:] == ("bin", "llama",
                                                                                             "llama-server.exe")
    llm = create_llm(s)
    assert isinstance(llm, LlamaCppClient) and llm.model == MODEL
    assert describe_llm(llm, s) == f"Local: {MODEL} (llama.cpp)"


def test_ollama_and_gemini_are_selectable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    s = Settings()
    llm = create_llm(s)
    assert isinstance(llm, OllamaClient) and llm.model == "qwen2.5:1.5b" and s.is_local
    assert describe_llm(llm, s) == "Local: qwen2.5:1.5b (Ollama)"

    monkeypatch.setenv("LLM_PROVIDER", "Gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("RAG_TOP_K", "4")
    s = Settings()
    assert s.llm_provider == "gemini" and not s.is_local and s.top_k == 4
    assert create_llm(s) is None and describe_llm(None, s).startswith("Cloud: ")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    gem = create_llm(Settings())
    assert gem is not None and accepts_images(gem)


def test_invalid_provider_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        Settings()


# ============================================================================= launcher: llama-server lifecycle

def test_server_command_binds_locally_with_alias_and_one_slot(tmp_path: Path) -> None:
    cmd = llama_server.server_command(tmp_path / "llama-server.exe", tmp_path / f"{MODEL}.gguf",
                                      "http://127.0.0.1:11434", ctx=4096, threads=2)
    assert cmd[1:3] == ["-m", str(tmp_path / f"{MODEL}.gguf")]
    joined = " ".join(cmd)
    for part in ("--host 127.0.0.1", "--port 11434", "-c 4096", f"--alias {MODEL}", "--parallel 1", "-t 2"):
        assert part in joined


def test_ensure_llama_server_reuses_a_running_server(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(llama_server, "health", lambda url, timeout_s=3.0: 200)
    monkeypatch.setattr(llama_server, "start_server", lambda *a: pytest.fail("must not start a second server"))
    status = llama_server.ensure_llama_server("http://127.0.0.1:11434", tmp_path / "x.exe", tmp_path / "m.gguf")
    assert status.running and status.process is None


@pytest.mark.parametrize("missing,needle", [("binary", "llama.cpp Windows CPU release"), ("model", "model file")])
def test_ensure_llama_server_explains_missing_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, missing: str,
                                                    needle: str) -> None:
    binary, model = tmp_path / "llama-server.exe", tmp_path / "m.gguf"
    (model if missing == "binary" else binary).write_bytes(b"x")
    monkeypatch.setattr(llama_server, "health", lambda url, timeout_s=3.0: None)
    status = llama_server.ensure_llama_server("http://127.0.0.1:11434", binary, model)
    assert not status.running and needle in status.message


class FakeProc:
    def __init__(self, exit_code: int | None = None) -> None:
        self.returncode = exit_code
        self.terminated = False

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = 0

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def kill(self) -> None: ...


def test_ensure_llama_server_starts_and_waits_for_the_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    binary, model = tmp_path / "llama-server.exe", tmp_path / f"{MODEL}.gguf"
    binary.write_bytes(b"x")
    model.write_bytes(b"x")
    states = iter([None, None, 503, 503, 200])  # down -> starting -> loading -> ready
    proc = FakeProc()
    started: list[list[str]] = []
    monkeypatch.setattr(llama_server, "health", lambda url, timeout_s=3.0: next(states))
    monkeypatch.setattr(llama_server, "start_server", lambda cmd, log=None: started.append(cmd) or proc)
    status = llama_server.ensure_llama_server("http://127.0.0.1:11434", binary, model)
    assert status.running and status.process is proc and len(started) == 1 and started[0][0] == str(binary)
    llama_server.stop_server(status.process)
    assert proc.terminated


def test_ensure_llama_server_reports_a_crash(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    binary, model = tmp_path / "llama-server.exe", tmp_path / "m.gguf"
    binary.write_bytes(b"x")
    model.write_bytes(b"x")
    monkeypatch.setattr(llama_server, "health", lambda url, timeout_s=3.0: None)
    monkeypatch.setattr(llama_server, "start_server", lambda cmd, log=None: FakeProc(exit_code=1))
    status = llama_server.ensure_llama_server("http://127.0.0.1:11434", binary, model, log_path=tmp_path / "l.log")
    assert not status.running and "exited with code 1" in status.message


def test_ensure_llama_server_never_starts_for_a_remote_host(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(llama_server, "health", lambda url, timeout_s=3.0: None)
    status = llama_server.ensure_llama_server("http://10.0.0.5:11434", tmp_path / "x", tmp_path / "y")
    assert not status.running and "remote" in status.message


def test_stop_server_ignores_none_and_exited() -> None:
    llama_server.stop_server(None)
    llama_server.stop_server(FakeProc(exit_code=0))  # type: ignore[arg-type]


# ============================================================================= launcher: Ollama checks

def test_ensure_ollama_reports_missing_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ollama_service, "server_version", lambda url, timeout_s=3.0: "0.40.22")
    monkeypatch.setattr(ollama_service, "installed_models", lambda url: set())
    status = ollama_service.ensure_ollama("http://127.0.0.1:11434/", ["qwen2.5:1.5b"])
    assert status.running and status.missing_models == ["qwen2.5:1.5b"] and "ollama pull qwen2.5:1.5b" in status.message


def test_ensure_ollama_starts_a_stopped_local_server(monkeypatch: pytest.MonkeyPatch) -> None:
    versions = iter([None, None, "0.40.22"])
    started: list[str] = []
    monkeypatch.setattr(ollama_service, "server_version", lambda url, timeout_s=3.0: next(versions))
    monkeypatch.setattr(ollama_service, "find_ollama_executable", lambda: "C:/ollama.exe")
    monkeypatch.setattr(ollama_service, "start_server", lambda exe, url: started.append(exe))
    monkeypatch.setattr(ollama_service, "installed_models", lambda url: {"qwen2.5:1.5b"})
    status = ollama_service.ensure_ollama("http://127.0.0.1:11434", ["qwen2.5:1.5b"])
    assert status.running and status.started and not status.missing_models and started == ["C:/ollama.exe"]


def test_ensure_ollama_explains_how_to_install(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ollama_service, "server_version", lambda url, timeout_s=3.0: None)
    monkeypatch.setattr(ollama_service, "find_ollama_executable", lambda: None)
    assert "winget install" in ollama_service.ensure_ollama("http://127.0.0.1:11434", ["m"]).message


# ============================================================================= live (real local model server)

@pytest.mark.live
def test_live_local_model_returns_schema_valid_json(live_llm) -> None:
    t0 = time.perf_counter()
    out = live_llm.generate_json("Reply with JSON only.", ["Is 2 + 2 equal to 4? Set found=true and answer='yes'."],
                                 ANSWER_SCHEMA)
    assert set(out) >= {"found", "answer", "used_sources"}
    assert time.perf_counter() - t0 < get_settings().llm_timeout_s



def test_llamacpp_generate_text_is_plain_text_without_a_grammar() -> None:
    rec = Recorder(completion("الآثار الجانبية الأكثر شيوعًا هي الإسهال [S1]."))
    out = llama(rec).generate_text("ترجم", "The most common side effect is diarrhea [S1].", max_tokens=120)
    assert out == "الآثار الجانبية الأكثر شيوعًا هي الإسهال [S1]."
    body = rec.bodies[0]
    assert "response_format" not in body and body["max_tokens"] == 120 and body["repeat_penalty"] == 1.1
    assert body["messages"] == [{"role": "system", "content": "ترجم"},
                                {"role": "user", "content": "The most common side effect is diarrhea [S1]."}]


def test_ollama_generate_text_has_no_format() -> None:
    rec = Recorder(ollama_reply("نص عربي [S1]"))
    assert ollama(rec).generate_text("ترجم", "text [S1]", max_tokens=90) == "نص عربي [S1]"
    assert "format" not in rec.bodies[0] and rec.bodies[0]["options"]["num_predict"] == 90

"""One-click launcher: start the local model server, start the PharmaLens server, wait for /health, then open
the web app in the browser.

LLM_PROVIDER=llamacpp (default): starts `bin/llama/llama-server.exe` with `models/<model>.gguf` on
LLAMA_SERVER_URL (http://127.0.0.1:11434), waits until the model is loaded and stops it again on exit (an
already-running server is reused and left alone). LLM_PROVIDER=ollama: verifies Ollama, starting `ollama serve` in
the background if it is installed but stopped. A single FastAPI process then serves both the API and the web app
(http://127.0.0.1:8000). Ctrl+C stops everything. Used by run.bat and run.sh.

Usage:  python scripts/launch.py [--host 127.0.0.1] [--port 8000] [--timeout 240] [--no-browser] [--skip-llm]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import get_settings  # noqa: E402
from src.rag.llama_server import ensure_llama_server, stop_server  # noqa: E402
from src.rag.ollama_service import ensure_ollama  # noqa: E402

LLAMA_LOG = ROOT / "llama-server.log"
DEGRADED = ("[PharmaLens] The app will still start (search, safety checks, OCR and voice work), but answers need "
            "the local model.")


def start_local_llm() -> subprocess.Popen[bytes] | None:
    """Make sure the configured local model server answers. Returns a process this launcher started (to stop on
    exit), or None (already running, Ollama, cloud, or failed - failures are printed, never fatal)."""
    settings = get_settings()
    if settings.llm_provider == "gemini":
        print(f"[PharmaLens] LLM_PROVIDER=gemini: using the cloud model {settings.gemini_model}.")
        return None
    if settings.llm_provider == "ollama":
        print(f"[PharmaLens] Checking local Ollama at {settings.ollama_base_url} ...", flush=True)
        ollama = ensure_ollama(settings.ollama_base_url, [settings.ollama_model])
        if not ollama.running or ollama.missing_models:
            print(f"[PharmaLens] {ollama.message}", file=sys.stderr)
        if not ollama.running:
            print(DEGRADED, file=sys.stderr)
        else:
            print(f"[PharmaLens] Ollama {ollama.version} ready. Answers: {settings.ollama_model}", flush=True)
        return None

    print(f"[PharmaLens] Starting local model {settings.llama_model_name} (llama.cpp) on "
          f"{settings.llama_server_url} ...", flush=True)
    t0 = time.monotonic()
    status = ensure_llama_server(settings.llama_server_url, settings.llama_server_bin, settings.llama_model_path,
                                 ctx=settings.llama_ctx, threads=settings.llama_threads, log_path=LLAMA_LOG)
    if not status.running:
        print(f"[PharmaLens] {status.message}", file=sys.stderr)
        print(DEGRADED, file=sys.stderr)
        return None
    print(f"[PharmaLens] Local model {status.message} ({time.monotonic() - t0:.0f}s).", flush=True)
    return status.process


def is_healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=3) as resp:
            return resp.status == 200
    except (urllib.error.URLError, OSError):
        return False


def wait_for_health(url: str, server: subprocess.Popen[bytes], timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if server.poll() is not None:  # crashed during startup (port in use, missing index, ...)
            return False
        if is_healthy(url):
            return True
        time.sleep(0.5)
    return False


def stop(server: subprocess.Popen[bytes]) -> None:
    if server.poll() is not None:
        return
    server.terminate()
    try:
        server.wait(timeout=10)
    except subprocess.TimeoutExpired:
        server.kill()


def open_browser(url: str, enabled: bool) -> None:
    print(f"[PharmaLens] Web app: {url}", flush=True)
    if enabled:
        webbrowser.open(url, new=2)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--timeout", type=float, default=240.0, help="seconds to wait for the index to load")
    parser.add_argument("--no-browser", action="store_true", help="do not open the web app automatically")
    parser.add_argument("--skip-llm", action="store_true", help="do not check / start the local model server")
    args = parser.parse_args()

    app_url = f"http://{args.host}:{args.port}"
    health_url = f"{app_url}/health"

    if is_healthy(health_url):
        print(f"[PharmaLens] Server already running at {app_url} - reusing it.")
        open_browser(app_url, not args.no_browser)
        return 0

    llm_server = None if args.skip_llm else start_local_llm()
    print(f"[PharmaLens] Starting server on {app_url} (loading index and models)...", flush=True)
    try:
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", args.host, "--port", str(args.port)],
            cwd=ROOT,
        )
    except BaseException:
        stop_server(llm_server)
        raise
    try:
        t0 = time.monotonic()
        if not wait_for_health(health_url, server, args.timeout):
            print(f"[PharmaLens] Server did not become healthy at {health_url}. See the log above.", file=sys.stderr)
            return 1
        print(f"[PharmaLens] Ready in {time.monotonic() - t0:.0f}s. Press Ctrl+C to stop.", flush=True)
        open_browser(app_url, not args.no_browser)
        return server.wait()
    except KeyboardInterrupt:
        return 0
    finally:
        print("[PharmaLens] Stopping server...", flush=True)
        stop(server)
        stop_server(llm_server)  # only a model server this launcher started itself


if __name__ == "__main__":
    sys.exit(main())

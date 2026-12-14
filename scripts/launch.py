"""One-click launcher: start the FastAPI backend, wait for /health, then run the Streamlit UI.

The backend is stopped automatically when the UI exits (Ctrl+C). Used by run.bat and run.sh.

Usage:  python scripts/launch.py [--host 127.0.0.1] [--api-port 8000] [--ui-port 8501] [--timeout 240]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def is_healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=3) as resp:
            return resp.status == 200
    except (urllib.error.URLError, OSError):
        return False


def wait_for_health(url: str, backend: subprocess.Popen[bytes], timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if backend.poll() is not None:  # crashed during startup (port in use, missing index, ...)
            return False
        if is_healthy(url):
            return True
        time.sleep(1.0)
    return False


def stop(backend: subprocess.Popen[bytes]) -> None:
    if backend.poll() is not None:
        return
    backend.terminate()
    try:
        backend.wait(timeout=10)
    except subprocess.TimeoutExpired:
        backend.kill()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--ui-port", type=int, default=8501)
    parser.add_argument("--timeout", type=float, default=240.0, help="seconds to wait for the backend to load")
    args = parser.parse_args()

    api_url = f"http://{args.host}:{args.api_port}"
    health_url = f"{api_url}/health"
    backend: subprocess.Popen[bytes] | None = None

    if is_healthy(health_url):
        print(f"[PharmaLens] Backend already running at {api_url} - reusing it.")
    else:
        print(f"[PharmaLens] Starting backend on {api_url} (loading index and models)...", flush=True)
        backend = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", args.host, "--port", str(args.api_port)],
            cwd=ROOT,
        )
        t0 = time.monotonic()
        if not wait_for_health(health_url, backend, args.timeout):
            print(f"[PharmaLens] Backend did not become healthy at {health_url}. See the log above.",
                  file=sys.stderr)
            stop(backend)
            return 1
        print(f"[PharmaLens] Backend ready in {time.monotonic() - t0:.0f}s.", flush=True)

    print(f"[PharmaLens] Opening the UI on http://localhost:{args.ui_port} (Ctrl+C to stop).", flush=True)
    env = os.environ | {"PHARMALENS_API_URL": api_url}
    try:
        return subprocess.call(
            [sys.executable, "-m", "streamlit", "run", str(ROOT / "frontend" / "app.py"),
             "--server.port", str(args.ui_port), "--browser.gatherUsageStats", "false"],
            cwd=ROOT, env=env,
        )
    except KeyboardInterrupt:
        return 0
    finally:
        if backend is not None:
            print("[PharmaLens] Stopping backend...")
            stop(backend)


if __name__ == "__main__":
    sys.exit(main())

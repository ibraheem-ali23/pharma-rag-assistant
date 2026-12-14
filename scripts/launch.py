"""One-click launcher: start the PharmaLens server, wait for /health, then open the web app in the browser.

A single FastAPI process serves both the API and the web app (http://127.0.0.1:8000). Ctrl+C stops it.
Used by run.bat and run.sh.

Usage:  python scripts/launch.py [--host 127.0.0.1] [--port 8000] [--timeout 240] [--no-browser]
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
    args = parser.parse_args()

    app_url = f"http://{args.host}:{args.port}"
    health_url = f"{app_url}/health"

    if is_healthy(health_url):
        print(f"[PharmaLens] Server already running at {app_url} - reusing it.")
        open_browser(app_url, not args.no_browser)
        return 0

    print(f"[PharmaLens] Starting server on {app_url} (loading index and models)...", flush=True)
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", args.host, "--port", str(args.port)],
        cwd=ROOT,
    )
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


if __name__ == "__main__":
    sys.exit(main())

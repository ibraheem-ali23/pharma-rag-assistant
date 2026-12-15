"""Make sure the local Ollama server is up before PharmaLens starts (used by scripts/launch.py).

`ensure_ollama` pings the server; if it is down, the server is on this machine and Ollama is installed, it starts
`ollama serve` as a detached background process and waits for it. It then reports which configured models are
missing so the user gets an exact `ollama pull ...` command instead of a failed first question.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import httpx

LOCAL_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


@dataclass
class OllamaStatus:
    running: bool
    started: bool = False
    version: str = ""
    missing_models: list[str] = field(default_factory=list)
    message: str = ""


def find_ollama_executable() -> str | None:
    """`ollama` on PATH, or the default per-user install location on Windows."""
    found = shutil.which("ollama")
    if found:
        return found
    if sys.platform == "win32":
        candidate = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
        if candidate.is_file():
            return str(candidate)
    return None


def server_version(base_url: str, timeout_s: float = 3.0) -> str | None:
    try:
        resp = httpx.get(f"{base_url}/api/version", timeout=timeout_s)
        return str(resp.json().get("version", "")) if resp.status_code == 200 else None
    except (httpx.HTTPError, ValueError):
        return None


def installed_models(base_url: str) -> set[str]:
    resp = httpx.get(f"{base_url}/api/tags", timeout=5.0)
    resp.raise_for_status()
    names: set[str] = set()
    for m in resp.json().get("models", []):
        name = str(m.get("name", ""))
        names.add(name)
        if name.endswith(":latest"):
            names.add(name.removesuffix(":latest"))
    return names


def start_server(executable: str, base_url: str) -> subprocess.Popen[bytes]:
    """`ollama serve` in the background, bound to the configured host:port, surviving this console."""
    parsed = urlparse(base_url)
    env = {**os.environ, "OLLAMA_HOST": f"{parsed.hostname}:{parsed.port or 11434}"}
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    return subprocess.Popen([executable, "serve"], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, creationflags=flags, close_fds=True,
                            start_new_session=sys.platform != "win32")


def ensure_ollama(base_url: str, models: list[str], wait_s: float = 30.0) -> OllamaStatus:
    base_url = base_url.rstrip("/")
    version = server_version(base_url)
    started = False
    if version is None:
        host = urlparse(base_url).hostname or ""
        executable = find_ollama_executable()
        if host not in LOCAL_HOSTS:
            return OllamaStatus(False, message=f"Ollama at {base_url} is not reachable (remote host: start it there).")
        if executable is None:
            return OllamaStatus(False, message="Ollama is not installed. Install it from https://ollama.com/download "
                                               "(Windows: winget install -e --id Ollama.Ollama).")
        start_server(executable, base_url)
        started = True
        deadline = time.monotonic() + wait_s
        while version is None and time.monotonic() < deadline:
            time.sleep(0.5)
            version = server_version(base_url)
        if version is None:
            return OllamaStatus(False, started=True, message=f"Started `ollama serve` but {base_url} did not answer "
                                                             f"within {wait_s:.0f}s.")
    try:
        available = installed_models(base_url)
    except httpx.HTTPError as exc:
        return OllamaStatus(True, started, version, message=f"Ollama is running but listing models failed: {exc}")
    missing = [m for m in dict.fromkeys(models) if m and m not in available]
    message = "" if not missing else "Missing models - run: " + " && ".join(f"ollama pull {m}" for m in missing)
    return OllamaStatus(True, started, version, missing, message)

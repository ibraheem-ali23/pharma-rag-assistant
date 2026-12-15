"""Start and supervise the local llama.cpp model server (used by scripts/launch.py).

`ensure_llama_server` reuses a server that is already answering; otherwise it starts
`bin/llama/llama-server.exe -m models/<model>.gguf --host 127.0.0.1 --port 11434` as a child process and waits
until /health reports the model loaded. It returns the process it started (or None) so the launcher can stop it
on exit, and explains exactly what to download when the binary or the GGUF file is missing.
"""
from __future__ import annotations

import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import httpx

LOCAL_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


@dataclass
class LlamaServerStatus:
    running: bool
    process: subprocess.Popen[bytes] | None = None
    message: str = ""


def health(base_url: str, timeout_s: float = 3.0) -> int | None:
    """HTTP status of /health (200 ready, 503 loading), or None when nothing listens."""
    try:
        return httpx.get(f"{base_url}/health", timeout=timeout_s).status_code
    except httpx.HTTPError:
        return None


def server_command(binary: Path, model: Path, base_url: str, ctx: int = 4096, threads: int = 0,
                   alias: str | None = None) -> list[str]:
    parsed = urlparse(base_url)
    cmd = [str(binary), "-m", str(model), "--host", parsed.hostname or "127.0.0.1",
           "--port", str(parsed.port or 11434), "-c", str(ctx), "--alias", alias or model.stem,
           "--parallel", "1"]  # one viva user: the whole context goes to a single request slot
    if threads > 0:
        cmd += ["-t", str(threads)]
    return cmd


def start_server(cmd: list[str], log_path: Path | None = None) -> subprocess.Popen[bytes]:
    out = open(log_path, "ab") if log_path else subprocess.DEVNULL  # noqa: SIM115 - handle lives with the child
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    return subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                            creationflags=flags)


def ensure_llama_server(base_url: str, binary: Path, model: Path, ctx: int = 4096, threads: int = 0,
                        wait_s: float = 180.0, log_path: Path | None = None) -> LlamaServerStatus:
    base_url = base_url.rstrip("/")
    if health(base_url) == 200:
        return LlamaServerStatus(True, message="already running")
    if (urlparse(base_url).hostname or "") not in LOCAL_HOSTS:
        return LlamaServerStatus(False, message=f"model server at {base_url} is not reachable (remote host)")
    if not binary.is_file():
        return LlamaServerStatus(False, message=f"llama-server not found at {binary}: download the llama.cpp "
                                                f"Windows CPU release zip and extract it into {binary.parent}")
    if not model.is_file():
        return LlamaServerStatus(False, message=f"model file not found at {model}: download "
                                                f"{model.name} into {model.parent}")

    proc = start_server(server_command(binary, model, base_url, ctx, threads), log_path)
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            hint = f" (see {log_path})" if log_path else ""
            return LlamaServerStatus(False, message=f"llama-server exited with code {proc.returncode}{hint}")
        if health(base_url) == 200:
            return LlamaServerStatus(True, process=proc, message="started")
        time.sleep(0.5)
    stop_server(proc)
    return LlamaServerStatus(False, message=f"llama-server did not load the model within {wait_s:.0f}s")


def stop_server(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()

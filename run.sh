#!/usr/bin/env bash
# PharmaLens one-click launcher (Linux / macOS / Git Bash): starts the local model server (llama.cpp,
# 127.0.0.1:11434), then starts PharmaLens and opens http://127.0.0.1:8000.
set -euo pipefail
cd "$(dirname "$0")"
if [ -f .venv/bin/activate ]; then
  source .venv/bin/activate
elif [ -f .venv/Scripts/activate ]; then  # Git Bash on Windows
  source .venv/Scripts/activate
else
  echo "[PharmaLens] .venv not found. Create it first:"
  echo "    python -m venv .venv && .venv/bin/python -m pip install -r requirements.txt"
  exit 1
fi
exec python scripts/launch.py "$@"

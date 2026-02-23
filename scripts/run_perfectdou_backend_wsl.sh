#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if ! command -v python3.7 >/dev/null 2>&1; then
  echo "python3.7 not found. Install Python 3.7 in WSL first." >&2
  exit 1
fi

exec python3.7 backend/perfectdou_server.py --host 0.0.0.0 --port 5000

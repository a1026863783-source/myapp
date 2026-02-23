#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

echo "[INFO] Starting backend stack..."
echo "[INFO] Current project only requires PerfectDou backend on :5000"

exec ./scripts/run_perfectdou_backend_wsl.sh

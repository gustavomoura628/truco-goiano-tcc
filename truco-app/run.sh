#!/usr/bin/env bash
# Inicia o servidor local do truco-app (FastAPI + WebSocket).
# Uso: ./run.sh            (http://localhost:8765)
#      PORT=9000 ./run.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data
PORT=${PORT:-8765}
if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
elif [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"
else
  PY="python3"
fi
exec env PORT="$PORT" "$PY" server.py

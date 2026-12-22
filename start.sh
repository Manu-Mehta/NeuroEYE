#!/usr/bin/env bash
# Run NeuroEYE locally (Git Bash, macOS or Linux): bash start.sh
set -e
cd "$(dirname "$0")"

PY=python
command -v $PY >/dev/null 2>&1 || PY=python3
[ -d backend/venv ] || $PY -m venv backend/venv
if [ -f backend/venv/Scripts/python.exe ]; then VPY="$PWD/backend/venv/Scripts/python.exe"; else VPY="$PWD/backend/venv/bin/python"; fi
"$VPY" -m pip install -q -r backend/requirements.txt
(cd frontend && npm install --no-audit --no-fund)

(cd backend && exec "$VPY" -m uvicorn app.main:app --port 8000) &
BACKEND=$!
trap 'kill $BACKEND 2>/dev/null' EXIT
echo "Open http://localhost:3000  (press Ctrl+C to stop)"
cd frontend && npm run dev

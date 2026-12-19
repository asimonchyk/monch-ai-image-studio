#!/usr/bin/env bash
# Development: backend with auto-reload on :7860, Vite dev server on :5173.
set -euo pipefail
cd "$(dirname "$0")/.."
export STUDIO_DATA_DIR=${STUDIO_DATA_DIR:-$(pwd)/data}
(cd backend && .venv/bin/uvicorn app.main:create_app --factory --host 127.0.0.1 --port 7860 --reload) &
BACK=$!
trap 'kill $BACK' EXIT
cd frontend && npm run dev

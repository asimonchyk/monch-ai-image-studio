#!/usr/bin/env bash
# Start the studio on http://127.0.0.1:7860 (serves the built frontend too).
set -euo pipefail
cd "$(dirname "$0")/.."
export STUDIO_DATA_DIR=${STUDIO_DATA_DIR:-$(pwd)/data}
[ -f config.yaml ] && export STUDIO_CONFIG=${STUDIO_CONFIG:-$(pwd)/config.yaml}
cd backend
exec .venv/bin/python -m app.main "$@"

#!/usr/bin/env bash
# Local AI Image Studio - installer for Linux and macOS.
# Creates backend/.venv, installs PyTorch for the detected GPU, installs the
# backend, builds the frontend. Downloads no AI models.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)

PY=${PYTHON:-}
if [ -z "$PY" ]; then
  for c in python3.15 python3.14 python3.13 python3.12 python3; do
    if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)'; then PY=$c; break; fi
  done
fi
[ -n "$PY" ] || { echo "Python 3.12+ is required (3.15 recommended)." >&2; exit 1; }
echo "Using $($PY --version)"

# --- choose the PyTorch build ---------------------------------------------
if [ -n "${TORCH_INDEX:-}" ]; then
  INDEX=$TORCH_INDEX
elif command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
  GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
  CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 || echo "")
  echo "Detected GPU: $GPU (compute capability ${CAP:-unknown})"
  DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || echo "")
  MAJOR=${CAP%%.*}
  DRV=${DRIVER%%.*}
  if [ -n "$MAJOR" ] && [ "$MAJOR" -ge 7 ] 2>/dev/null && [ "$CAP" != "7.0" ] && [ -n "$DRV" ] && [ "$DRV" -ge 580 ] 2>/dev/null; then
    INDEX=https://download.pytorch.org/whl/cu132   # latest PyTorch; CUDA 13 needs Turing+ and driver 580+
  else
    INDEX=https://download.pytorch.org/whl/cu126   # GTX 10xx (Pascal) or an older driver
  fi
elif [ "$(uname)" = "Darwin" ]; then
  INDEX=""   # default PyPI wheels include Apple MPS support
else
  echo "No NVIDIA GPU detected: installing the CPU build of PyTorch."
  INDEX=https://download.pytorch.org/whl/cpu
fi

# --- backend ----------------------------------------------------------------
cd "$ROOT/backend"
[ -d .venv ] || "$PY" -m venv .venv
VPY="$ROOT/backend/.venv/bin/python"
"$VPY" -m pip install --upgrade pip wheel >/dev/null
if [ -n "$INDEX" ]; then
  echo "Installing PyTorch from $INDEX"
  "$VPY" -m pip install torch torchvision --index-url "$INDEX"
else
  "$VPY" -m pip install torch torchvision
fi
"$VPY" -m pip install -r requirements.txt -r requirements-dev.txt

# --- frontend ---------------------------------------------------------------
cd "$ROOT/frontend"
if command -v npm >/dev/null; then
  npm install --no-audit --no-fund
  npm run build
else
  echo "npm not found: skipping the frontend build. Install Node.js 24+ and run 'npm install && npm run build' in frontend/." >&2
fi

mkdir -p "$ROOT/data/models/inbox"
echo
"$VPY" "$ROOT/scripts/check_gpu.py" || true
echo
echo "Installed. Start the studio with:  ./scripts/start.sh"
echo "Then open http://127.0.0.1:7860 and install models from the Model Manager."

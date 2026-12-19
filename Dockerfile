# ---- frontend build -------------------------------------------------------
FROM node:26-slim AS frontend
WORKDIR /src
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci --no-audit --no-fund || npm install --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---- runtime ----------------------------------------------------------------
FROM python:3.15-slim
# cu132 wheels (PyTorch 2.16) bundle the CUDA runtime and support GTX 16xx / RTX 20xx
# and newer with driver 580+. Build with --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu126
# for GTX 10xx (Pascal) or older drivers, or .../whl/cpu for a CPU-only image.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu132
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    STUDIO_DATA_DIR=/data STUDIO_HOST=0.0.0.0 STUDIO_ALLOW_REMOTE=true \
    STUDIO_FRONTEND_DIST=/app/frontend/dist
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install torch torchvision --index-url ${TORCH_INDEX}
WORKDIR /app/backend
COPY backend/requirements.txt ./
RUN pip install -r requirements.txt
COPY backend/app ./app
COPY --from=frontend /src/dist /app/frontend/dist
RUN useradd -m -u 1000 studio && mkdir -p /data && chown studio /data
USER studio
VOLUME ["/data"]
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:7860/api/health')"
CMD ["python", "-m", "app.main"]

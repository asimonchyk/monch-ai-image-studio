# Security Policy

## What runs

Local AI Image Studio is a self-hosted web app. When you start it, it runs:

- a Python web server (FastAPI and Uvicorn) that serves the interface and a REST API on `127.0.0.1:7860`,
- PyTorch and Hugging Face diffusers, which run the image models on your GPU or CPU.

It reads and writes only inside its data folder (`data/` by default). Files are served by id, never by path. It contacts the network only to download a model after you confirm it (see [PRIVACY.md](PRIVACY.md)).

## Things to know

- **No authentication.** The API has no login. The server refuses to listen on a non-loopback address unless you set `allow_remote: true`. If you do, put it behind a reverse proxy with authentication, and never expose it directly to the internet.
- **Model files are code-adjacent.** Upscaler checkpoints are loaded with weights-only unpickling, and Stable Diffusion checkpoints are loaded offline. Still, only import model files from sources you trust.
- **Uploads** are checked for type and size, and oversized or malformed images are rejected.

## Reporting a vulnerability

If you find a security problem, for example a way to read files outside the data folder, run code through an upload or model import, or reach the API from another site, please report it privately through [GitHub's private vulnerability reporting](https://github.com/asimonchyk/monch-ai-image-studio/security/advisories/new) instead of opening a public issue.

Only the latest release is supported.

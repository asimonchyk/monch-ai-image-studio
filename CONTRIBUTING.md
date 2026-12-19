# Contributing

Thanks for helping improve Local AI Image Studio.

## Reporting problems

- **Bugs:** open an [issue](https://github.com/asimonchyk/monch-ai-image-studio/issues/new/choose) with your GPU, operating system, PyTorch build and the error. The **Dashboard** and `backend/.venv/bin/python scripts/check_gpu.py` show most of what is needed.
- **Security problems:** report them privately, as described in [SECURITY.md](SECURITY.md).
- **Ideas:** open a suggestion issue.

## What's where

| Path | Contents |
| --- | --- |
| `backend/app/` | FastAPI app: routes (`api.py`), flows (`services.py`), job queue, model catalog, storage |
| `backend/app/engine/` | Diffusion pipelines, tiled upscaling, face restoration, enhancement |
| `backend/tests/` | pytest suite; runs on the CPU and downloads nothing |
| `frontend/src/` | React and TypeScript interface |
| `scripts/` | Install, start and dev scripts, GPU check |
| `Dockerfile`, `docker-compose*.yml` | Container builds for GPU and CPU |

## Local development

```bash
./scripts/install.sh      # or TORCH_INDEX=https://download.pytorch.org/whl/cpu ./scripts/install.sh
./scripts/dev.sh          # backend with auto-reload on :7860, Vite on :5173
```

Before opening a pull request:

```bash
cd backend && .venv/bin/python -m pytest
cd ../frontend && npm run build
```

Keep the studio local-first: no telemetry, no calls to external services, and no model downloads without the user's confirmation.

## Changelog

Add a line under **Unreleased** in [CHANGELOG.md](CHANGELOG.md) for every change a user would notice.

## Releasing

1. Update the version in `backend/pyproject.toml` and `frontend/package.json`.
2. Move the **Unreleased** entries in `CHANGELOG.md` to a new version section with today's date, and update the compare links.
3. Commit, tag `v<version>` and push the tag.

By contributing you agree that your contributions are licensed under the [MIT License](LICENSE) and that you follow the [Code of Conduct](CODE_OF_CONDUCT.md).

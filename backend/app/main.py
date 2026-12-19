"""FastAPI application entry point.

Run with ``python -m app.main`` (binds to 127.0.0.1:7860 by default).
"""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .api import register_error_handlers, router
from .config import Settings, get_settings
from .services import Studio

log = logging.getLogger("studio")


def _frontend_dir(settings: Settings) -> Path | None:
    candidates = [settings.frontend_dist] if settings.frontend_dist else []
    here = Path(__file__).resolve().parent
    candidates += [here.parent.parent / "frontend" / "dist", here.parent / "static"]
    for c in candidates:
        if c and (c / "index.html").is_file():
            return c
    return None


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        studio = Studio(settings)
        app.state.studio = studio
        studio.start()
        log.info("Data directory: %s", settings.root)
        try:
            yield
        finally:
            studio.stop()

    app = FastAPI(title="Local AI Image Studio", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    register_error_handlers(app)
    app.include_router(router)

    dist = _frontend_dir(settings)
    if dist:
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            if path == "api" or path.startswith("api/"):
                raise HTTPException(404, "Not found")
            f = (dist / path).resolve()
            if path and f.is_file() and f.is_relative_to(dist.resolve()):
                return FileResponse(f)
            return FileResponse(dist / "index.html")

    return app


def main() -> None:
    import uvicorn

    settings = get_settings()
    logging.basicConfig(level=settings.log_level.upper(), format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    if not settings.is_loopback() and not settings.allow_remote:
        log.error(
            "Refusing to bind to %s: the studio is local-only by default. Set STUDIO_ALLOW_REMOTE=true "
            "if you really want to expose it on your network (there is no authentication).",
            settings.host,
        )
        sys.exit(2)
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, log_level=settings.log_level)


if __name__ == "__main__":
    main()

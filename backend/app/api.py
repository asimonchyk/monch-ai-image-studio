"""REST API routes."""

from __future__ import annotations

import json
import shutil
import tempfile
import time
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from . import __version__
from .hardware import compatibility_report, gpu_status, system_memory
from .jobs import UserFacingError
from .models_registry import CATALOG, catalog_view
from .schemas import (
    DefaultModelRequest,
    DownloadRequest,
    EnhanceRequest,
    ExportRequest,
    GenerateRequest,
    ImagePatch,
    Img2ImgRequest,
    ImportPathRequest,
    UpscaleRequest,
)
from .services import Studio
from .storage import StorageError, safe_path

router = APIRouter(prefix="/api")


def studio(request: Request) -> Studio:
    return request.app.state.studio


def _job_response(job) -> dict[str, Any]:
    return {"job_id": job.id, "status": job.status, "type": job.type}


async def _read_limited(f: UploadFile, limit: int) -> bytes:
    chunks, size = [], 0
    while True:
        chunk = await f.read(1 << 20)
        if not chunk:
            break
        size += len(chunk)
        if size > limit:
            raise HTTPException(413, f"File exceeds the {limit // 2**20} MB limit.")
        chunks.append(chunk)
    return b"".join(chunks)


# ---------------------------------------------------------------------------
# inference jobs
# ---------------------------------------------------------------------------


@router.post("/generate", status_code=202)
def generate(req: GenerateRequest, s: Studio = Depends(studio)):
    return _job_response(s.submit_generate(req))


@router.post("/img2img", status_code=202)
def img2img(req: Img2ImgRequest, s: Studio = Depends(studio)):
    return _job_response(s.submit_img2img(req))


@router.post("/upscale", status_code=202)
def upscale(req: UpscaleRequest, s: Studio = Depends(studio)):
    return _job_response(s.submit_upscale(req))


@router.post("/enhance", status_code=202)
def enhance(req: EnhanceRequest, s: Studio = Depends(studio)):
    return _job_response(s.submit_enhance(req))


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------


@router.get("/jobs")
def list_jobs(active: bool = False, limit: int = Query(50, ge=1, le=300), s: Studio = Depends(studio)):
    return {"jobs": s.jobs.list(active_only=active, limit=limit)}


@router.get("/jobs/{job_id}")
def get_job(job_id: str, s: Studio = Depends(studio)):
    job = s.jobs.get_public(job_id)
    if not job:
        raise HTTPException(404, "Job not found.")
    return job


@router.post("/jobs/{job_id}/cancel")
@router.delete("/jobs/{job_id}")
def cancel_job(job_id: str, s: Studio = Depends(studio)):
    job = s.jobs.cancel(job_id)
    if not job:
        raise HTTPException(404, "Job not found.")
    return job.public(include_preview=False)


# ---------------------------------------------------------------------------
# uploads & images
# ---------------------------------------------------------------------------


@router.post("/uploads", status_code=201)
async def upload(file: UploadFile = File(...), s: Studio = Depends(studio)):
    data = await _read_limited(file, s.settings.max_upload_mb * 2**20)
    return s.storage.save_upload(data, file.filename)


@router.get("/images/{image_id}")
def image_meta(image_id: str, s: Studio = Depends(studio)):
    rec = s.storage.get(image_id)
    return {**rec, **s.storage.lineage(image_id)}


@router.get("/images/{image_id}/file")
def image_file(image_id: str, download: bool = False, original: bool = False, s: Studio = Depends(studio)):
    rec = s.storage.get(image_id)
    path = s.storage.original_path(rec) if original else s.storage.file_path(rec)
    name = None
    if download:
        stem = (rec.get("original_name") and Path(rec["original_name"]).stem) or f"{rec['kind']}-{image_id[:8]}"
        name = f"{stem}-{rec['width']}x{rec['height']}{path.suffix}" if not original else rec.get("original_name") or path.name
    return FileResponse(path, filename=name, headers={"Cache-Control": "private, max-age=31536000, immutable"})


@router.get("/images/{image_id}/thumb")
def image_thumb(image_id: str, s: Studio = Depends(studio)):
    rec = s.storage.get(image_id)
    return FileResponse(s.storage.file_path(rec, "thumb_path"), headers={"Cache-Control": "private, max-age=31536000, immutable"})


# ---------------------------------------------------------------------------
# history / library
# ---------------------------------------------------------------------------


@router.get("/history")
def history(
    q: str | None = Query(None, max_length=200),
    kind: str | None = Query(None, description="comma separated kinds"),
    favorite: bool | None = None,
    model: str | None = None,
    sort: str = Query("newest", pattern="^(newest|oldest|largest)$"),
    limit: int = Query(60, ge=1, le=500),
    offset: int = Query(0, ge=0),
    s: Studio = Depends(studio),
):
    kinds = [k for k in (kind or "").split(",") if k] or None
    items, total = s.db.list_images(q=q, kinds=kinds, favorite=favorite, model=model, sort=sort, limit=limit, offset=offset)
    return {"items": items, "total": total, "limit": limit, "offset": offset, "models": s.db.distinct_models()}


@router.get("/history/{image_id}")
def history_item(image_id: str, s: Studio = Depends(studio)):
    return image_meta(image_id, s)


@router.patch("/history/{image_id}")
def patch_history(image_id: str, patch: ImagePatch, s: Studio = Depends(studio)):
    s.storage.get(image_id)
    fields = patch.model_dump(exclude_none=True)
    if "favorite" in fields:
        fields["favorite"] = int(fields["favorite"])
    return s.db.update_image(image_id, **fields)


@router.delete("/history/{image_id}")
def delete_history(image_id: str, s: Studio = Depends(studio)):
    s.storage.delete(image_id)
    return {"deleted": image_id}


@router.post("/history/export")
def export_history(req: ExportRequest, s: Studio = Depends(studio)):
    tmp = tempfile.NamedTemporaryFile(prefix="export-", suffix=".zip", dir=s.settings.tmp_dir, delete=False)
    tmp.close()
    meta = []
    with zipfile.ZipFile(tmp.name, "w", compression=zipfile.ZIP_STORED) as z:
        for image_id in dict.fromkeys(req.ids):
            try:
                rec = s.storage.get(image_id)
                path = s.storage.file_path(rec)
            except StorageError:
                continue
            arc = f"{rec['kind']}-{image_id[:8]}-{rec['width']}x{rec['height']}{path.suffix}"
            z.write(path, arc)
            meta.append({k: v for k, v in rec.items() if k not in ("path", "thumb_path")} | {"file": arc})
        if req.include_metadata:
            z.writestr("metadata.json", json.dumps(meta, indent=2))
    if not meta:
        Path(tmp.name).unlink(missing_ok=True)
        raise HTTPException(404, "None of the requested images exist.")
    name = f"image-studio-export-{time.strftime('%Y%m%d-%H%M%S')}.zip"
    return FileResponse(tmp.name, filename=name, media_type="application/zip", background=BackgroundTask(Path(tmp.name).unlink, missing_ok=True))


@router.get("/stats")
def stats(s: Studio = Depends(studio)):
    return s.db.stats()


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------


@router.get("/models")
def models(s: Studio = Depends(studio)):
    prof = s.profile()
    installed = s.registry.installed()
    installed_ids = {m["id"] for m in installed}
    prefs = s.prefs.get()
    defaults = {"diffusion": prefs.default_diffusion_model, "upscaler": prefs.default_upscaler, "face": prefs.default_face_model}
    catalog = [catalog_view(c, prof.vram_gb, c.id in installed_ids) for c in CATALOG]
    cat_by_id = {c["id"]: c for c in catalog}
    for m in installed:
        c = cat_by_id.get(m["id"])
        m["compatibility"] = c["compatibility"] if c else None
        m["vram_min_gb"] = c["vram_min_gb"] if c else None
        m["vram_rec_gb"] = c["vram_rec_gb"] if c else None
        m["license"] = c["license"] if c else None
        m["is_default"] = defaults.get(m["kind"]) == m["id"]
    active = {j["params"].get("model_id"): j["id"] for j in s.jobs.list(active_only=True) if j["type"] == "download"}
    return {
        "installed": installed,
        "catalog": catalog,
        "defaults": defaults,
        "downloads": active,
        "loaded": {"diffusion": s._diffusion.status() if s._diffusion else None, "networks": s.sr.loaded()},
        "vram_gb": prof.vram_gb,
        "inbox_dir": str(s.settings.inbox_dir),
    }


@router.post("/models/{model_id}/download", status_code=202)
def download_model(model_id: str, req: DownloadRequest, s: Studio = Depends(studio)):
    if not req.confirm:
        raise HTTPException(400, "Downloading a model requires explicit approval: send {\"confirm\": true}.")
    return _job_response(s.submit_download(model_id, req.allow_incompatible))


@router.delete("/models/{model_id}")
def delete_model(model_id: str, s: Studio = Depends(studio)):
    s.remove_model(model_id)
    return {"deleted": model_id}


@router.post("/models/{model_id}/default")
def set_default(model_id: str, s: Studio = Depends(studio)):
    m = s.registry.get(model_id)
    if not m:
        raise HTTPException(404, "Model is not installed.")
    key = {"diffusion": "default_diffusion_model", "upscaler": "default_upscaler", "face": "default_face_model"}[m["kind"]]
    s.prefs.update({key: model_id})
    return {"kind": m["kind"], "default": model_id}


@router.post("/models/defaults/{kind}")
def set_default_kind(kind: str, req: DefaultModelRequest, s: Studio = Depends(studio)):
    key = {"diffusion": "default_diffusion_model", "upscaler": "default_upscaler", "face": "default_face_model"}.get(kind)
    if not key:
        raise HTTPException(400, "Unknown kind.")
    if req.model_id and not s.registry.get(req.model_id):
        raise HTTPException(404, "Model is not installed.")
    s.prefs.update({key: req.model_id})
    return {"kind": kind, "default": req.model_id}


@router.get("/models/inbox")
def model_inbox(s: Studio = Depends(studio)):
    return {"files": s.registry.inbox_files(), "dirs": [str(p) for p in s.registry.allowed_import_roots()]}


@router.post("/models/import", status_code=201)
async def import_model_upload(
    file: UploadFile = File(...),
    kind: str = Form(...),
    name: str | None = Form(None),
    s: Studio = Depends(studio),
):
    filename = Path(file.filename or "model.bin").name
    tmpdir = Path(tempfile.mkdtemp(dir=s.settings.tmp_dir))
    dest = tmpdir / filename
    limit = s.settings.max_model_upload_gb * 2**30
    size = 0
    try:
        with open(dest, "wb") as out:
            while chunk := await file.read(8 << 20):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, "Model file is too large.")
                out.write(chunk)
        rec = s.registry.import_file(dest, kind, name=name, move=True)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return rec


@router.post("/models/import-path", status_code=201)
def import_model_path(req: ImportPathRequest, s: Studio = Depends(studio)):
    src = s.registry.resolve_import_path(req.path)
    return s.registry.import_file(src, req.kind, name=req.name, move=req.move)


@router.post("/models/rescan")
def rescan_models(s: Studio = Depends(studio)):
    s.registry.rescan()
    return {"installed": s.registry.installed()}


@router.post("/models/unload")
def unload_models(s: Studio = Depends(studio)):
    if s.jobs.current("gpu"):
        raise HTTPException(409, "A job is running; models are unloaded when it finishes.")
    if s._diffusion:
        s._diffusion.unload()
    s.sr.clear()
    from .engine.device import free_memory

    free_memory()
    return {"ok": True}


# ---------------------------------------------------------------------------
# system & settings
# ---------------------------------------------------------------------------


@router.get("/system/gpu")
def system_gpu(s: Studio = Depends(studio)):
    st = gpu_status()
    torch_mem = None
    if s._diffusion is not None or s.sr.loaded():
        from .engine.device import vram_snapshot

        torch_mem = vram_snapshot()
    used_pct = None
    if st.memory_total_mb:
        used_pct = round(100 * (st.memory_used_mb or 0) / st.memory_total_mb, 1)
    return {
        **asdict(st),
        "memory_used_pct": used_pct,
        "torch": torch_mem,
        "current_job": s.jobs.current("gpu"),
        "current_download": s.jobs.current("io"),
        "queued": len([j for j in s.jobs.list(active_only=True) if j["status"] == "queued"]),
        "loaded": {"diffusion": s._diffusion.status() if s._diffusion else None, "networks": s.sr.loaded()},
        "ram": system_memory(),
    }


@router.get("/system/info")
def system_info(s: Studio = Depends(studio)):
    rep = compatibility_report()
    return {
        "version": __version__,
        "profile": s.profile().as_dict(),
        "compatibility": rep,
        "data_dir": str(s.settings.root),
        "bind": f"{s.settings.host}:{s.settings.port}",
        "telemetry": False,
    }


@router.get("/settings")
def get_prefs(s: Studio = Depends(studio)):
    return {"preferences": s.prefs.get().model_dump(), "profile": s.profile().as_dict()}


@router.put("/settings")
def put_prefs(patch: dict[str, Any], s: Studio = Depends(studio)):
    try:
        prefs = s.prefs.update(patch)
    except Exception as e:  # pydantic validation
        raise HTTPException(422, str(e)) from e
    # a different device/precision/offload requires reloading the pipeline
    if s._diffusion and not s.jobs.current("gpu"):
        s._diffusion.unload()
    return {"preferences": prefs.model_dump(), "profile": s.profile().as_dict()}


@router.get("/health")
def health():
    return {"ok": True, "version": __version__}


def register_error_handlers(app) -> None:
    from fastapi.responses import JSONResponse

    @app.exception_handler(UserFacingError)
    async def _user_error(_req, exc: UserFacingError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(StorageError)
    async def _storage_error(_req, exc: StorageError):
        msg = str(exc)
        code = 404 if "not found" in msg.lower() or "missing" in msg.lower() else 400
        return JSONResponse(status_code=code, content={"detail": msg})


__all__ = ["router", "register_error_handlers", "safe_path"]

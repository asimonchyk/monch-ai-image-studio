"""Application services: wires storage, models, engines and jobs together.

Each public ``submit_*`` method validates the request synchronously (so the API
can answer 400/404 immediately) and enqueues a job whose body runs on the GPU
worker thread.
"""

from __future__ import annotations

import base64
import binascii
import io
import logging
import threading
import time
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageFilter

from .config import PreferencesStore, Settings
from .db import Database
from .hardware import HardwareProfile, detect_profile
from .jobs import Job, JobContext, JobManager, UserFacingError
from .models_registry import CATALOG_BY_ID, ModelRegistry
from .schemas import EnhanceOps, EnhanceRequest, GenerateRequest, Img2ImgRequest, UpscaleRequest
from .storage import Storage, StorageError

log = logging.getLogger("studio.services")


class SRCache:
    """Keeps small SR / face networks in system RAM; moves them to the GPU on use."""

    def __init__(self, registry: ModelRegistry):
        self.registry = registry
        self._cache: dict[str, Any] = {}
        self._lock = threading.Lock()

    def get(self, model: dict[str, Any], device: str) -> Any:
        from .engine.sr_models import load_spandrel

        with self._lock:
            desc = self._cache.get(model["id"])
            if desc is None:
                desc = load_spandrel(self.registry.abs_path(model), device="cpu")
                self._cache[model["id"]] = desc
        desc.to(device)
        return desc

    def offload(self) -> None:
        with self._lock:
            for d in self._cache.values():
                try:
                    d.to("cpu").float()
                except Exception:  # noqa: BLE001
                    pass

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()

    def loaded(self) -> list[str]:
        return list(self._cache)


class Studio:
    def __init__(self, settings: Settings):
        settings.ensure_dirs()
        self.settings = settings
        self.db = Database(settings.db_path)
        self.storage = Storage(settings, self.db)
        self.prefs = PreferencesStore(settings.root / "preferences.json")
        self.registry = ModelRegistry(settings)
        self.jobs = JobManager(self.db, on_job_end=self._after_job, thermal_limit=lambda: self.prefs.get().thermal_limit_c)
        self._diffusion = None
        self.sr = SRCache(self.registry)

    # lazily import torch-heavy engine so the API starts instantly
    @property
    def diffusion(self):
        if self._diffusion is None:
            from .engine.diffusion import DiffusionEngine

            self._diffusion = DiffusionEngine(self.registry)
        return self._diffusion

    def start(self) -> None:
        self.jobs.start()

    def stop(self) -> None:
        self.jobs.stop()
        self.db.close()

    def profile(self) -> HardwareProfile:
        return detect_profile(self.prefs.get())

    def _after_job(self, job: Job) -> None:
        if job.queue != "gpu":
            return
        from .engine.device import free_memory

        self.sr.offload()
        if not self.prefs.get().keep_models_loaded:
            self.sr.clear()
            if self._diffusion:
                self._diffusion.unload()
        free_memory()

    def _device(self, requested: str, prof: HardwareProfile) -> str:
        if requested == "cpu" or prof.device == "cpu":
            return "cpu"
        return "cuda"

    # ======================================================================
    # Generation
    # ======================================================================
    def submit_generate(self, req: GenerateRequest) -> Job:
        model = self._pick_diffusion(req.model_id, need="txt2img")
        params = req.model_dump()
        params["model_id"] = model["id"]
        return self.jobs.submit("generate", params, lambda ctx: self._job_generate(ctx, req, model))

    def _pick_diffusion(self, model_id: str | None, need: str) -> dict[str, Any]:
        default = model_id or self.prefs.get().default_diffusion_model
        if need in ("inpaint", "outpaint") and not model_id:
            inp = [m for m in self.registry.installed("diffusion") if m["family"] == "sd15-inpaint"]
            if inp:
                return inp[0]
        if default and not self.registry.get(default):
            if model_id:
                raise UserFacingError(f"Model '{model_id}' is not installed.")
            default = None
        if default:
            m = self.registry.require(default, "diffusion")
        else:
            regular = [m for m in self.registry.installed("diffusion") if m["family"] != "sd15-inpaint"]
            m = regular[0] if regular else self.registry.require(None, "diffusion")
        if m["family"] == "sd15-inpaint" and need in ("txt2img", "img2img", "variation"):
            regular = [x for x in self.registry.installed("diffusion") if x["family"] != "sd15-inpaint"]
            if model_id or not regular:
                raise UserFacingError(
                    f"'{m['name']}' is an inpainting model and can only be used for inpainting/outpainting. "
                    "Install or choose a regular model (e.g. Stable Diffusion 1.5)."
                )
            m = regular[0]
        return m

    def _job_generate(self, ctx: JobContext, req: GenerateRequest, model: dict[str, Any]) -> dict[str, Any]:
        from .engine.diffusion import resolve_seed

        prof = self.profile()
        ctx.progress(0.0, f"Loading {model['name']}", stage="load")
        base_seed = resolve_seed(req.seed)
        n = req.batch_count
        images: list[dict[str, Any]] = []
        t0 = time.time()
        for i in range(n):
            ctx.check()
            seed = (base_seed + i) % 2**32
            kwargs = {
                "prompt": req.prompt,
                "negative_prompt": req.negative_prompt or None,
                "width": req.width,
                "height": req.height,
                "num_inference_steps": req.steps,
                "guidance_scale": req.cfg_scale,
            }
            img = self.diffusion.run(
                model, prof, "txt2img", kwargs,
                seed=seed, sampler=req.sampler, size=(req.width, req.height),
                steps_label=lambda s, t, i=i: f"Image {i + 1}/{n} - step {s}/{t}",
                ctx=ctx, progress_base=i / n, progress_span=1 / n,
            )
            rec = self.storage.save_output(
                img,
                kind="generate",
                job_id=ctx.id,
                prompt=req.prompt,
                negative_prompt=req.negative_prompt,
                model=model["id"],
                seed=seed,
                params={
                    "width": req.width, "height": req.height, "steps": req.steps, "cfg_scale": req.cfg_scale,
                    "sampler": req.sampler, "batch_index": i, "device": prof.device, "precision": prof.precision,
                },
                embed_metadata=self.prefs.get().embed_metadata,
            )
            images.append(rec)
            ctx.job.result = {"images": images, "seed": base_seed}
        return {"images": images, "seed": base_seed, "seconds": round(time.time() - t0, 1), "loaded": self.diffusion.status()}

    # ======================================================================
    # Image-to-image / inpaint / outpaint / variations
    # ======================================================================
    def submit_img2img(self, req: Img2ImgRequest) -> Job:
        src = self.storage.get(req.image_id)
        need = req.mode
        model = self._pick_diffusion(req.model_id, need=need)
        mask = None
        if req.mode == "inpaint":
            if not req.mask_image:
                raise UserFacingError("Inpainting needs a mask: paint over the area to change.")
            mask = decode_mask(req.mask_image)
            if np.asarray(mask).max() < 16:
                raise UserFacingError("The mask is empty: paint over the area you want to change.")
        if req.mode == "outpaint":
            o = req.outpaint
            if not o or not (o.left or o.right or o.top or o.bottom):
                raise UserFacingError("Choose how many pixels to extend on at least one side.")
        if req.mode in ("img2img",) and not req.prompt.strip():
            raise UserFacingError("Describe what the image should become (prompt is empty).")
        params = req.model_dump(exclude={"mask_image"})
        params["model_id"] = model["id"]
        params["source_image"] = src["id"]
        return self.jobs.submit(req.mode, params, lambda ctx: self._job_img2img(ctx, req, model, mask))

    def _job_img2img(self, ctx: JobContext, req: Img2ImgRequest, model: dict[str, Any], mask: Image.Image | None) -> dict[str, Any]:
        from .engine.diffusion import build_outpaint_canvas, composite_keep_original, fit_size, resolve_seed

        prof = self.profile()
        src, rec = self.storage.load(req.image_id, mode="RGB")
        default_side = 1024 if model["family"] == "sdxl" else prof.max_recommended_px
        max_side = req.max_side or default_side
        prompt = req.prompt.strip() or (rec.get("prompt") or "" if req.mode == "variation" else req.prompt)
        negative = req.negative_prompt or (rec.get("negative_prompt") or "" if req.mode == "variation" else "")
        ctx.progress(0.0, f"Loading {model['name']}", stage="load")

        call: dict[str, Any] = {
            "prompt": prompt,
            "negative_prompt": negative or None,
            "num_inference_steps": req.steps,
            "guidance_scale": req.cfg_scale,
            "strength": req.strength,
        }
        keep_mask: Image.Image | None = None
        original_for_composite: Image.Image | None = None
        if req.mode in ("img2img", "variation"):
            mode = "img2img"
            w, h = fit_size(src.width, src.height, max_side)
            call["image"] = src.resize((w, h), Image.Resampling.LANCZOS)
        elif req.mode == "inpaint":
            mode = "inpaint"
            assert mask is not None
            m = mask.resize(src.size, Image.Resampling.LANCZOS)
            if req.mask_blur:
                m = m.filter(ImageFilter.GaussianBlur(req.mask_blur))
            w, h = fit_size(src.width, src.height, max_side)
            if req.inpaint_area == "masked":
                # only the masked region (plus padding) is diffused at full working resolution
                call.update(image=src, mask_image=m, width=w, height=h, padding_mask_crop=req.mask_padding)
            else:
                call.update(image=src.resize((w, h), Image.Resampling.LANCZOS), mask_image=m.resize((w, h), Image.Resampling.LANCZOS), width=w, height=h)
                keep_mask, original_for_composite = m, src
        else:  # outpaint
            mode = "inpaint"
            o = req.outpaint
            assert o is not None
            canvas, m = build_outpaint_canvas(src, o.left, o.right, o.top, o.bottom)
            w, h = fit_size(canvas.width, canvas.height, max_side)
            call.update(image=canvas.resize((w, h), Image.Resampling.LANCZOS), mask_image=m.resize((w, h), Image.Resampling.LANCZOS), width=w, height=h)
            call["strength"] = 1.0 if model["family"] == "sd15-inpaint" else max(req.strength, 0.9)
            keep_mask, original_for_composite = m, canvas

        base_seed = resolve_seed(req.seed)
        n = req.batch_count
        images = []
        for i in range(n):
            ctx.check()
            seed = (base_seed + i) % 2**32
            img = self.diffusion.run(
                model, prof, mode, call, seed=seed, sampler=req.sampler, size=(w, h),
                steps_label=lambda s, t, i=i: f"Image {i + 1}/{n} - step {s}/{t}",
                ctx=ctx, progress_base=i / n, progress_span=1 / n,
            )
            if keep_mask is not None and original_for_composite is not None:
                img = composite_keep_original(img, original_for_composite, keep_mask)
            out = self.storage.save_output(
                img,
                kind=req.mode,
                parent_id=rec["id"],
                job_id=ctx.id,
                prompt=prompt or None,
                negative_prompt=negative or None,
                model=model["id"],
                seed=seed,
                params={
                    "mode": req.mode, "strength": call["strength"], "steps": req.steps, "cfg_scale": req.cfg_scale,
                    "sampler": req.sampler, "working_size": f"{w}x{h}", "inpaint_area": req.inpaint_area if req.mode == "inpaint" else None,
                    "outpaint": req.outpaint.model_dump() if req.outpaint else None, "batch_index": i,
                },
                embed_metadata=self.prefs.get().embed_metadata,
            )
            images.append(out)
            ctx.job.result = {"images": images, "seed": base_seed}
        return {"images": images, "seed": base_seed}

    # ======================================================================
    # Upscaling
    # ======================================================================
    def submit_upscale(self, req: UpscaleRequest) -> Job:
        from .engine.upscale import TARGETS, target_size

        src = self.storage.get(req.image_id)
        model = self._pick_upscaler(req.model_id, req.factor if req.mode == "factor" else None)
        if req.mode == "factor":
            tw, th = target_size(src["width"], src["height"], factor=req.factor)
        else:
            tw, th = target_size(src["width"], src["height"], long_edge=TARGETS[req.target])
        if tw * th > self.settings.max_output_pixels:
            raise UserFacingError(
                f"Output would be {tw}x{th} ({tw * th / 1e6:.0f} MP), above the {self.settings.max_output_pixels / 1e6:.0f} MP limit."
            )
        if tw <= src["width"]:
            raise UserFacingError(f"The image is already {src['width']}x{src['height']}; choose a larger target.")
        if req.enhance and req.enhance.face.enabled:
            self._pick_face(req.enhance.face.model_id)
        params = req.model_dump()
        params.update(model_id=model["id"], output_size=[tw, th])
        return self.jobs.submit("upscale", params, lambda ctx: self._job_upscale(ctx, req, model, tw, th))

    def _pick_upscaler(self, model_id: str | None, factor: float | None) -> dict[str, Any]:
        if model_id:
            return self.registry.require(model_id, "upscaler")
        ups = self.registry.installed("upscaler")
        if factor and factor <= 2:
            x2 = [m for m in ups if m.get("scale") == 2]
            if x2:
                return x2[0]
        default = self.prefs.get().default_upscaler
        if default and self.registry.get(default):
            return self.registry.require(default, "upscaler")
        preferred = [m for m in ups if m["id"] == "realesrgan-x4plus"]
        return preferred[0] if preferred else self.registry.require(None, "upscaler")

    def _pick_face(self, model_id: str | None) -> dict[str, Any]:
        if model_id:
            return self.registry.require(model_id, "face")
        default = self.prefs.get().default_face_model
        if default and self.registry.get(default):
            return self.registry.require(default, "face")
        return self.registry.require(None, "face")

    def _make_upscaler(self, model: dict[str, Any], device: str, tile: int, overlap: int | None, prof: HardwareProfile):
        from .engine.upscale import TiledUpscaler, UpscaleOptions

        p = self.prefs.get()
        opts = UpscaleOptions(
            tile=tile or p.tile_size,
            overlap=p.tile_overlap if overlap is None else overlap,
            device=device,
            half=prof.precision == "fp16",
            cpu_fallback=p.cpu_fallback,
        )
        return TiledUpscaler(lambda dev: self.sr.get(model, dev), opts)

    def _job_upscale(self, ctx: JobContext, req: UpscaleRequest, model: dict[str, Any], tw: int, th: int) -> dict[str, Any]:
        prof = self.profile()
        device = self._device(req.device, prof)
        if device == "cuda":
            self.diffusion.park()  # free VRAM held by a resident SD pipeline
        src, rec = self.storage.load(req.image_id, mode=None)
        if src.mode not in ("RGB", "RGBA"):
            src = src.convert("RGB")
        t0 = time.time()
        ctx.progress(0.0, f"Loading {model['name']}", stage="load")
        up = self._make_upscaler(model, device, req.tile_size, req.tile_overlap, prof)
        span = 0.75 if (req.enhance and req.enhance.any_enabled()) else 0.97
        out = up.upscale(src, tw, th, progress=lambda f, m: ctx.progress(f * span, m, stage="upscale"), check=ctx.check)
        warnings = list(up.retries)
        applied: list[str] = []
        if req.enhance and req.enhance.any_enabled():
            alpha = out.getchannel("A") if out.mode == "RGBA" else None
            arr, applied, w2 = self._apply_enhance(np.asarray(out.convert("RGB")), req.enhance, device, prof, ctx, span, 0.97)
            warnings += w2
            out = Image.fromarray(arr)
            if alpha is not None:
                out.putalpha(alpha)
        ctx.progress(0.98, "Saving", stage="save")
        saved = self.storage.save_output(
            out,
            kind="upscale",
            parent_id=rec["id"],
            job_id=ctx.id,
            prompt=rec.get("prompt"),
            negative_prompt=rec.get("negative_prompt"),
            model=model["id"],
            params={
                "upscaler": model["id"], "source_size": f"{src.width}x{src.height}", "output_size": f"{tw}x{th}",
                "mode": req.mode, "factor": req.factor if req.mode == "factor" else None,
                "target": req.target if req.mode == "resolution" else None,
                "device": up.used_device, "tile_size": up.used_tile, "enhancements": applied,
                "seconds": round(time.time() - t0, 1),
            },
            embed_metadata=self.prefs.get().embed_metadata,
        )
        return {"images": [saved], "warnings": warnings, "seconds": round(time.time() - t0, 1)}

    # ======================================================================
    # Enhancement
    # ======================================================================
    def submit_enhance(self, req: EnhanceRequest) -> Job:
        self.storage.get(req.image_id)
        if not req.operations.any_enabled():
            raise UserFacingError("Enable at least one enhancement.")
        if req.operations.face.enabled:
            self._pick_face(req.operations.face.model_id)
        if req.operations.detail.enabled:
            self._pick_detail_model(req.operations.detail.model_id)
        return self.jobs.submit("enhance", req.model_dump(), lambda ctx: self._job_enhance(ctx, req))

    def _pick_detail_model(self, model_id: str | None) -> dict[str, Any]:
        if model_id:
            return self.registry.require(model_id, "upscaler")
        ups = self.registry.installed("upscaler")
        for pref in ("realesr-general-x4v3", "realesrgan-x4plus", "realesrgan-x2plus"):
            for m in ups:
                if m["id"] == pref:
                    return m
        return self.registry.require(None, "upscaler")

    def _job_enhance(self, ctx: JobContext, req: EnhanceRequest) -> dict[str, Any]:
        prof = self.profile()
        device = self._device(req.device, prof)
        if device == "cuda" and (req.operations.detail.enabled or req.operations.face.enabled):
            self.diffusion.park()
        src, rec = self.storage.load(req.image_id, mode=None)
        alpha = src.getchannel("A") if src.mode == "RGBA" else None
        t0 = time.time()
        arr, applied, warnings = self._apply_enhance(np.asarray(src.convert("RGB")), req.operations, device, prof, ctx, 0.0, 0.96)
        out = Image.fromarray(arr)
        if alpha is not None:
            out.putalpha(alpha)
        saved = self.storage.save_output(
            out,
            kind="enhance",
            parent_id=rec["id"],
            job_id=ctx.id,
            prompt=rec.get("prompt"),
            negative_prompt=rec.get("negative_prompt"),
            model=rec.get("model"),
            params={"operations": req.operations.model_dump(), "applied": applied, "seconds": round(time.time() - t0, 1)},
            embed_metadata=self.prefs.get().embed_metadata,
        )
        return {"images": [saved], "applied": applied, "warnings": warnings}

    def _apply_enhance(
        self, arr: np.ndarray, ops: EnhanceOps, device: str, prof: HardwareProfile, ctx: JobContext, p0: float, p1: float
    ) -> tuple[np.ndarray, list[str], list[str]]:
        from .engine import enhance as E

        steps: list[tuple[str, Callable[[np.ndarray], np.ndarray]]] = []
        warnings: list[str] = []
        if ops.denoise.enabled:
            steps.append(("Noise reduction", lambda a: E.denoise(a, ops.denoise.strength)))
        if ops.detail.enabled:
            steps.append(("Detail recovery", lambda a: self._detail_recovery(a, ops, device, prof, ctx, warnings)))
        if ops.face.enabled:
            steps.append(("Face enhancement", lambda a: self._face_restore(a, ops, device, ctx, warnings)))
        if ops.color.enabled:
            steps.append(("Color correction", lambda a: E.color_correct(a, ops.color.strength)))
        if ops.contrast.enabled:
            c = ops.contrast

            def _contrast(a: np.ndarray) -> np.ndarray:
                if c.auto:
                    a = E.auto_contrast(a, 1.0)
                return E.adjust(a, c.contrast, c.brightness, c.saturation, c.gamma)

            steps.append(("Contrast adjustment", _contrast))
        if ops.texture.enabled:
            steps.append(("Texture enhancement", lambda a: E.texture(a, ops.texture.strength)))
        if ops.sharpen.enabled:
            steps.append(("Sharpening", lambda a: E.sharpen(a, ops.sharpen.amount, ops.sharpen.radius)))
        applied = []
        for i, (name, fn) in enumerate(steps):
            ctx.progress(p0 + (p1 - p0) * i / len(steps), name, stage="enhance")
            arr = fn(arr)
            applied.append(name)
        return arr, applied, warnings

    def _detail_recovery(self, arr, ops, device, prof, ctx, warnings) -> np.ndarray:
        """Run an SR network and fold the result back to the original size."""
        import cv2

        model = self._pick_detail_model(ops.detail.model_id)
        up = self._make_upscaler(model, device, 0, None, prof)
        desc = self.sr.get(model, device)
        out, _, _ = up.run_pass(desc, arr, 1.0, device, lambda d, n: ctx.progress(None, f"Detail recovery: tile {d}/{n}"), ctx.check)
        warnings += up.retries
        s = ops.detail.strength
        return cv2.addWeighted(out, s, arr, 1 - s, 0)

    def _face_restore(self, arr, ops, device, ctx, warnings) -> np.ndarray:
        from .engine.faces import FaceRestorer

        model = self._pick_face(ops.face.model_id)
        if model["family"] == "yunet":
            raise UserFacingError("The YuNet detector is not a restoration model; choose GFPGAN or CodeFormer.")
        desc = self.sr.get(model, device)
        yunet = self.registry.get("yunet-face-detector")
        yunet_path = self.registry.abs_path(yunet) if yunet else None
        if not yunet:
            warnings.append("YuNet face detector not installed: using the basic detector (less accurate alignment).")
        restorer = FaceRestorer(desc, model["family"])
        try:
            out, n = restorer.restore(arr, yunet_path=yunet_path, device=device, strength=ops.face.strength, fidelity=ops.face.fidelity, check=ctx.check)
        except Exception as e:
            from .engine.device import is_oom

            if is_oom(e) and device == "cuda":
                warnings.append("GPU out of memory during face restoration; used the CPU instead.")
                desc = self.sr.get(model, "cpu")
                out, n = FaceRestorer(desc, model["family"]).restore(arr, yunet_path=yunet_path, device="cpu", strength=ops.face.strength, fidelity=ops.face.fidelity, check=ctx.check)
            else:
                raise
        if n == 0:
            warnings.append("No faces were detected, so face enhancement made no changes.")
        return out

    # ======================================================================
    # Models
    # ======================================================================
    def submit_download(self, model_id: str, allow_incompatible: bool) -> Job:
        from .models_registry import compatibility

        entry = CATALOG_BY_ID.get(model_id)
        if not entry:
            raise StorageError(f"'{model_id}' is not in the model catalog.")
        if self.registry.get(model_id):
            raise UserFacingError(f"{entry.name} is already installed.")
        for j in self.jobs.list(active_only=True):
            if j["type"] == "download" and j["params"].get("model_id") == model_id:
                raise UserFacingError(f"{entry.name} is already being downloaded.")
        prof = self.profile()
        comp = compatibility(entry.vram_min_gb, entry.vram_rec_gb, prof.vram_gb, entry.kind)
        if comp["level"] == "incompatible" and not allow_incompatible:
            raise UserFacingError(f"{entry.name}: {comp['note']} Pass allow_incompatible to download anyway.")
        return self.jobs.submit(
            "download",
            {"model_id": model_id, "name": entry.name, "size_bytes": entry.size_bytes},
            lambda ctx: {"model": self.registry.download(entry, ctx)},
            queue_name="io",
        )

    def remove_model(self, model_id: str) -> None:
        if self._diffusion and self._diffusion.loaded and self._diffusion.loaded.model_id == model_id:
            if self.jobs.current("gpu"):
                raise UserFacingError("That model is in use by a running job.")
            self._diffusion.unload()
        self.sr._cache.pop(model_id, None)
        self.registry.remove(model_id)
        p = self.prefs.get()
        for key in ("default_diffusion_model", "default_upscaler", "default_face_model"):
            if getattr(p, key) == model_id:
                self.prefs.update({key: None})


def decode_mask(data_url: str) -> Image.Image:
    try:
        b64 = data_url.split(",", 1)[1] if data_url.startswith("data:") else data_url
        raw = base64.b64decode(b64, validate=False)
        img = Image.open(io.BytesIO(raw))
        img.load()
    except (binascii.Error, ValueError, OSError) as e:
        raise UserFacingError("The mask image could not be decoded.") from e
    if img.width * img.height > 64_000_000:
        raise UserFacingError("Mask image is too large.")
    if img.mode in ("RGBA", "LA"):
        a = np.asarray(img.getchannel("A"))
        if a.min() == 255:
            # fully opaque (a browser canvas always exports RGBA): white = repaint, black = keep
            return img.convert("L")
        # strokes on a transparent background: any painted pixel is repainted
        return Image.fromarray(a)
    return img.convert("L")

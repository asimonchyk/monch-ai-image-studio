"""Stable Diffusion pipelines (txt2img, img2img, inpaint, outpaint) for low VRAM.

Memory strategy (chosen from the hardware profile, overridable in Settings):

* FP16 weights on CUDA (FP32 on CPU and on GTX 16xx cards).
* ``none``: whole pipeline on the GPU (SD 1.5 FP16 needs ~2.5 GB, fine on 6 GB).
* ``model``: model CPU offload - one sub-model on the GPU at a time.
* ``sequential``: sequential CPU offload - lowest VRAM, slowest.
* Attention slicing for large resolutions, VAE slicing + tiling so decoding a
  1024px+ image never spikes VRAM.

Only one diffusion model is held at a time; switching models unloads the old
one first. On CUDA OOM a call is retried with progressively more conservative
settings (attention slicing -> model offload -> sequential offload).
"""

from __future__ import annotations

import logging
import random
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch
from PIL import Image, ImageFilter

from ..hardware import HardwareProfile
from ..jobs import JobCancelled, JobContext, UserFacingError
from ..models_registry import ModelRegistry
from .device import dtype_for, free_memory, is_oom
from .preview import latents_to_preview

log = logging.getLogger("studio.diffusion")

SCHEDULERS = {
    "dpmpp_2m": ("DPMSolverMultistepScheduler", {}),
    "dpmpp_2m_karras": ("DPMSolverMultistepScheduler", {"use_karras_sigmas": True}),
    "euler_a": ("EulerAncestralDiscreteScheduler", {}),
    "euler": ("EulerDiscreteScheduler", {}),
    "ddim": ("DDIMScheduler", {}),
    "unipc": ("UniPCMultistepScheduler", {}),
    "lms": ("LMSDiscreteScheduler", {}),
    "pndm": ("PNDMScheduler", {}),
}
OFFLOAD_ORDER = ["none", "model", "sequential"]
SD_FAMILIES = ("sd15", "sd15-inpaint", "sd2")


@dataclass
class Loaded:
    model_id: str
    family: str
    device: str
    precision: str
    offload: str
    base: Any  # the pipeline as loaded
    derived: dict[str, Any] = field(default_factory=dict)
    parked: bool = False


def _diffusers():
    import diffusers

    diffusers.utils.logging.set_verbosity_error()
    diffusers.utils.logging.disable_progress_bar()
    return diffusers


class DiffusionEngine:
    def __init__(self, registry: ModelRegistry):
        self.registry = registry
        self.loaded: Loaded | None = None
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ loading
    def status(self) -> dict[str, Any] | None:
        l = self.loaded
        if not l:
            return None
        return {"model_id": l.model_id, "family": l.family, "device": l.device, "precision": l.precision, "offload": l.offload, "parked": l.parked}

    def unload(self) -> None:
        with self._lock:
            if self.loaded:
                log.info("Unloading diffusion model %s", self.loaded.model_id)
                try:
                    self.loaded.base.remove_all_hooks()
                except Exception:  # noqa: BLE001
                    pass
                self.loaded = None
            free_memory()

    def park(self) -> None:
        """Move a resident pipeline to system RAM so another model can use the GPU."""
        with self._lock:
            l = self.loaded
            if l and l.device == "cuda" and l.offload == "none" and not l.parked:
                l.base.to("cpu")
                l.parked = True
                free_memory()
            elif l and l.offload != "none":
                try:
                    l.base.maybe_free_model_hooks()
                except Exception:  # noqa: BLE001
                    pass
                free_memory()

    def _config_dir_for(self, family: str) -> Path:
        want = "sd15-inpaint" if family == "sd15-inpaint" else family
        for m in self.registry.installed("diffusion"):
            if m["format"] == "diffusers" and m["family"] == want:
                return self.registry.abs_path(m)
        if family == "sd15-inpaint":
            raise UserFacingError(
                "Loading a single-file inpainting checkpoint needs the 'Stable Diffusion 1.5 Inpainting' model "
                "installed (its configuration files are reused). Install it in the Model Manager."
            )
        names = {"sd15": "Stable Diffusion 1.5", "sdxl": "Stable Diffusion XL 1.0 Base", "sd2": "a Stable Diffusion 2.x"}
        raise UserFacingError(
            f"Loading a single-file checkpoint needs {names.get(family, family)} (diffusers format) installed, "
            "because its tokenizer and configuration files are reused offline. Install it in the Model Manager."
        )

    def _pipeline_class(self, family: str):
        d = _diffusers()
        return {
            "sd15": d.StableDiffusionPipeline,
            "sd2": d.StableDiffusionPipeline,
            "sd15-inpaint": d.StableDiffusionInpaintPipeline,
            "sdxl": d.StableDiffusionXLPipeline,
        }.get(family, d.DiffusionPipeline)

    def ensure(self, model: dict[str, Any], prof: HardwareProfile, offload: str | None = None) -> Loaded:
        offload = offload or prof.offload
        if prof.device == "cpu":
            offload = "none"
        with self._lock:
            l = self.loaded
            if l and l.model_id == model["id"] and l.device == prof.device and l.precision == prof.precision and l.offload == offload:
                if l.parked:
                    l.base.to("cuda")
                    l.parked = False
                return l
            self.unload()
            t0 = time.time()
            family = model["family"]
            dtype = dtype_for(prof.precision, prof.device)
            path = self.registry.abs_path(model)
            cls = self._pipeline_class(family)
            kwargs: dict[str, Any] = {"torch_dtype": dtype}
            if family in SD_FAMILIES:
                kwargs.update(safety_checker=None, requires_safety_checker=False)
            try:
                if model["format"] == "diffusers":
                    has_fp16 = any(path.glob("*/*.fp16.safetensors"))
                    has_full = any(p for p in path.glob("*/*.safetensors") if ".fp16." not in p.name)
                    if has_fp16 and not has_full:
                        kwargs["variant"] = "fp16"
                    elif has_fp16 and dtype == torch.float16:
                        kwargs["variant"] = "fp16"
                    pipe = cls.from_pretrained(str(path), local_files_only=True, **kwargs)
                else:
                    cfg = self._config_dir_for(family)
                    pipe = cls.from_single_file(str(path), config=str(cfg), local_files_only=True, **kwargs)
            except UserFacingError:
                raise
            except Exception as e:  # noqa: BLE001
                if is_oom(e):
                    raise
                raise UserFacingError(f"Failed to load model '{model['name']}': {e}") from e
            pipe.set_progress_bar_config(disable=True)
            self._apply_memory_mode(pipe, prof.device, offload)
            if hasattr(pipe, "vae"):
                if prof.vae_tiling and hasattr(pipe.vae, "enable_tiling"):
                    pipe.vae.enable_tiling()
                if hasattr(pipe.vae, "enable_slicing"):
                    pipe.vae.enable_slicing()
            self.loaded = Loaded(model["id"], family, prof.device, prof.precision, offload, pipe)
            log.info("Loaded %s (%s, %s, offload=%s) in %.1fs", model["id"], prof.device, prof.precision, offload, time.time() - t0)
            return self.loaded

    @staticmethod
    def _apply_memory_mode(pipe: Any, device: str, offload: str) -> None:
        if device == "cpu":
            pipe.to("cpu")
        elif offload == "sequential":
            pipe.enable_sequential_cpu_offload()
        elif offload == "model":
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")

    def _derived(self, l: Loaded, mode: str) -> Any:
        """img2img / inpaint pipelines sharing the loaded weights."""
        base_mode = "inpaint" if l.family == "sd15-inpaint" else "txt2img"
        if mode == base_mode:
            return l.base
        if mode in l.derived:
            return l.derived[mode]
        d = _diffusers()
        if l.family in ("sd15", "sd2"):
            cls = {"img2img": d.StableDiffusionImg2ImgPipeline, "inpaint": d.StableDiffusionInpaintPipeline}[mode]
        elif l.family == "sdxl":
            cls = {"img2img": d.StableDiffusionXLImg2ImgPipeline, "inpaint": d.StableDiffusionXLInpaintPipeline}[mode]
        elif l.family == "sd15-inpaint":
            if mode == "txt2img":
                raise UserFacingError("Inpainting models cannot generate from text alone; choose a regular model.")
            cls = d.StableDiffusionImg2ImgPipeline
        else:
            cls = {"img2img": d.AutoPipelineForImage2Image, "inpaint": d.AutoPipelineForInpainting}[mode]
        try:
            pipe = cls.from_pipe(l.base)
        except Exception as e:  # noqa: BLE001
            raise UserFacingError(f"This model does not support {mode}: {e}") from e
        pipe.set_progress_bar_config(disable=True)
        if l.device == "cuda" and l.offload != "none":
            self._apply_memory_mode(pipe, l.device, l.offload)
        l.derived[mode] = pipe
        return pipe

    # ------------------------------------------------------------------ running
    def _set_scheduler(self, pipe: Any, name: str) -> None:
        if name not in SCHEDULERS:
            raise UserFacingError(f"Unknown sampler '{name}'.")
        cls_name, extra = SCHEDULERS[name]
        d = _diffusers()
        cls = getattr(d, cls_name)
        if type(pipe.scheduler).__name__ == cls_name and all(pipe.scheduler.config.get(k) == v for k, v in extra.items()):
            return
        pipe.scheduler = cls.from_config(pipe.scheduler.config, **extra)

    def _want_slicing(self, prof: HardwareProfile, w: int, h: int) -> bool:
        if prof.attention_slicing:
            return True
        # beyond ~768x768 on <=6 GB cards slicing avoids attention spikes
        return prof.device == "cuda" and prof.vram_gb < 7.5 and w * h > 768 * 768

    def run(
        self,
        model: dict[str, Any],
        prof: HardwareProfile,
        mode: str,
        call_kwargs: dict[str, Any],
        *,
        seed: int,
        sampler: str,
        size: tuple[int, int],
        steps_label: Callable[[int, int], str],
        ctx: JobContext,
        progress_base: float,
        progress_span: float,
    ) -> Image.Image:
        """Run one image through ``mode`` with OOM escalation."""
        offload = prof.offload if prof.device == "cuda" else "none"
        slicing = self._want_slicing(prof, *size)
        while True:
            l = self.ensure(model, prof, offload)
            pipe = self._derived(l, mode)
            self._set_scheduler(pipe, sampler)
            if hasattr(pipe, "enable_attention_slicing"):
                if slicing:
                    pipe.enable_attention_slicing("auto")
                else:
                    pipe.disable_attention_slicing()
            generator = torch.Generator(device="cpu").manual_seed(seed)
            family = l.family

            def cb(p: Any, step: int, timestep: Any, kw: dict[str, Any]) -> dict[str, Any]:
                total = getattr(p, "num_timesteps", None) or call_kwargs.get("num_inference_steps", 1)
                preview = None
                if "latents" in kw and (step % 2 == 0 or step + 1 >= total):
                    try:
                        preview = latents_to_preview(kw["latents"], family)
                    except Exception:  # noqa: BLE001
                        preview = None
                ctx.progress(
                    progress_base + progress_span * min(1.0, (step + 1) / total) * 0.97,
                    steps_label(step + 1, total),
                    stage="denoise",
                    preview=preview,
                )
                return kw

            try:
                with torch.inference_mode():
                    out = pipe(
                        **call_kwargs,
                        generator=generator,
                        callback_on_step_end=cb,
                        callback_on_step_end_tensor_inputs=["latents"],
                        output_type="pil",
                    )
                img = out.images[0]
                if np.asarray(img).max() == 0:
                    raise UserFacingError(
                        "The model produced a completely black image, which usually means FP16 overflow. "
                        "Set Precision to FP32 in Settings and try again."
                    )
                return img
            except (JobCancelled, UserFacingError):
                raise
            except Exception as e:  # noqa: BLE001
                if not is_oom(e) or prof.device != "cuda":
                    raise
                free_memory()
                if not slicing:
                    slicing = True
                    log.warning("OOM: retrying with attention slicing")
                    ctx.progress(None, "Out of GPU memory - retrying with attention slicing")
                    continue
                idx = OFFLOAD_ORDER.index(offload)
                if idx + 1 < len(OFFLOAD_ORDER):
                    offload = OFFLOAD_ORDER[idx + 1]
                    log.warning("OOM: retrying with %s offload", offload)
                    ctx.progress(None, f"Out of GPU memory - retrying with {offload} CPU offload")
                    continue
                raise


# ---------------------------------------------------------------------------
# image preparation helpers
# ---------------------------------------------------------------------------


def round8(v: float) -> int:
    return max(64, int(round(v / 8)) * 8)


def fit_size(w: int, h: int, max_side: int) -> tuple[int, int]:
    r = min(1.0, max_side / max(w, h))
    return round8(w * r), round8(h * r)


def resolve_seed(seed: int | None) -> int:
    if seed is None or seed < 0:
        return random.randint(0, 2**32 - 1)
    return int(seed) % (2**32)


def build_outpaint_canvas(
    img: Image.Image, left: int, right: int, top: int, bottom: int, feather: int = 24
) -> tuple[Image.Image, Image.Image]:
    """Extend ``img`` and pre-fill the new area so the model has colour context."""
    w, h = img.size
    nw, nh = w + left + right, h + top + bottom
    src = np.asarray(img.convert("RGB"))
    # replicate edges, then smear with a heavy blur: gives plausible colours to denoise from
    canvas = cv2.copyMakeBorder(src, top, bottom, left, right, cv2.BORDER_REPLICATE)
    blurred = cv2.GaussianBlur(canvas, (0, 0), sigmaX=max(8, max(left, right, top, bottom) / 4))
    noise = np.random.default_rng().normal(0, 18, canvas.shape)
    fill = np.clip(blurred.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    mask = np.full((nh, nw), 255, np.uint8)
    f = feather
    mask[top + (f if top else 0) : top + h - (f if bottom else 0), left + (f if left else 0) : left + w - (f if right else 0)] = 0
    out = fill.copy()
    out[top : top + h, left : left + w] = src
    mask_img = Image.fromarray(mask).filter(ImageFilter.GaussianBlur(f / 3)) if f else Image.fromarray(mask)
    return Image.fromarray(out), mask_img


def composite_keep_original(result: Image.Image, original: Image.Image, mask: Image.Image) -> Image.Image:
    """Paste the original back wherever the mask is black (keeps untouched detail)."""
    if original.size != result.size:
        original = original.resize(result.size, Image.Resampling.LANCZOS)
    if mask.size != result.size:
        mask = mask.resize(result.size, Image.Resampling.LANCZOS)
    return Image.composite(result.convert("RGB"), original.convert("RGB"), mask.convert("L"))

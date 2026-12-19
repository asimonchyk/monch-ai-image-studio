"""VRAM-aware tiled super-resolution.

The image is cut into overlapping tiles; each tile runs through the network on
the GPU and is blended into a CPU-side canvas with linear feathering across the
overlap, so no seams are visible. Tile size is picked from free VRAM; on CUDA
out-of-memory the pass restarts with half the tile size, down to 64 px, and
finally falls back to the CPU if allowed.

Scale factors above the model's native scale are reached with multiple passes;
fractional factors (e.g. 4x model -> 2x output, or 3.75x to hit exactly 8K) are
handled by resizing each tile's output before blending, so the full-size
intermediate is never materialised.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..hardware import free_vram_bytes
from ..jobs import JobCancelled, UserFacingError
from .device import free_memory, is_oom

log = logging.getLogger("studio.upscale")

MIN_TILE = 64
TARGETS = {"2k": 2048, "4k": 3840, "8k": 7680}

ProgressFn = Callable[[float, str], None]


@dataclass
class UpscaleOptions:
    tile: int = 0  # 0 = auto
    overlap: int = 32
    device: str = "auto"  # auto | cuda | cpu
    half: bool = True
    cpu_fallback: bool = True


def auto_tile_size(device: str, scale: int, heavy: bool = True) -> int:
    """Largest safe tile edge (input px) for the free VRAM."""
    if device == "cpu":
        return 256
    free = free_vram_bytes() or 0
    gb = free / 1024**3
    # RRDB (Real-ESRGAN x4plus/UltraSharp) at fp16 needs ~0.9 GB at 256px, ~3 GB at 512px
    table = [(7.0, 512), (4.5, 384), (2.5, 256), (1.4, 192), (0.8, 128)]
    if not heavy:  # compact SRVGG models need far less
        table = [(3.0, 768), (1.5, 512), (0.8, 384), (0.4, 256)]
    for need, size in table:
        if gb >= need:
            return size
    return MIN_TILE


def target_size(w: int, h: int, *, factor: float | None = None, long_edge: int | None = None) -> tuple[int, int]:
    if long_edge:
        r = long_edge / max(w, h)
    elif factor:
        r = float(factor)
    else:
        raise UserFacingError("Choose an upscale factor or a target resolution.")
    return max(1, round(w * r)), max(1, round(h * r))


def plan_passes(w: int, tw: int, model_scale: int) -> list[float]:
    total = tw / w
    if total <= 1.0 + 1e-6:
        raise UserFacingError("The requested output is not larger than the input image.")
    passes: list[float] = []
    while total > model_scale * 1.0001:
        passes.append(float(model_scale))
        total /= model_scale
    passes.append(total)
    return passes


def _ramp(n: int, length: int) -> np.ndarray:
    return ((np.arange(n, dtype=np.float32) + 0.5) / max(1, length)).clip(0, 1)


def _tile_weight(h: int, w: int, ov_y: int, ov_x: int, top: bool, bottom: bool, left: bool, right: bool) -> np.ndarray:
    wy = np.ones(h, dtype=np.float32)
    wx = np.ones(w, dtype=np.float32)
    if top and ov_y:
        wy[:ov_y] = np.minimum(wy[:ov_y], _ramp(ov_y, ov_y))
    if bottom and ov_y:
        wy[-ov_y:] = np.minimum(wy[-ov_y:], _ramp(ov_y, ov_y)[::-1])
    if left and ov_x:
        wx[:ov_x] = np.minimum(wx[:ov_x], _ramp(ov_x, ov_x))
    if right and ov_x:
        wx[-ov_x:] = np.minimum(wx[-ov_x:], _ramp(ov_x, ov_x)[::-1])
    return wy[:, None] * wx[None, :]


def _starts(size: int, tile: int, step: int) -> list[int]:
    if size <= tile:
        return [0]
    s = list(range(0, size - tile, step))
    s.append(size - tile)
    return s


def run_tiled(
    model: Any,
    img: np.ndarray,
    out_scale: float,
    *,
    tile: int,
    overlap: int,
    device: str,
    half: bool,
    progress: Callable[[int, int], None] | None = None,
    check: Callable[[], None] | None = None,
) -> np.ndarray:
    """One SR pass. ``img`` is HxWx3 uint8; returns uint8 at ``out_scale``."""
    h, w = img.shape[:2]
    s = model.scale
    oh, ow = round(h * out_scale), round(w * out_scale)
    tile = max(MIN_TILE, tile)
    overlap = min(overlap, tile // 4)
    step = tile - overlap
    ys, xs = _starts(h, tile, step), _starts(w, tile, step)
    req = model.size_requirements
    mult = max(1, req.multiple_of)
    minimum = max(1, req.minimum)
    canvas = np.zeros((oh, ow, 3), dtype=np.float32)
    weight = np.zeros((oh, ow, 1), dtype=np.float32)
    dtype = torch.float16 if half else torch.float32
    total = len(ys) * len(xs)
    done = 0
    for y0 in ys:
        for x0 in xs:
            if check:
                check()
            th, tw = min(tile, h - y0), min(tile, w - x0)
            crop = img[y0 : y0 + th, x0 : x0 + tw]
            t = torch.from_numpy(np.array(crop, copy=True)).to(device).permute(2, 0, 1).unsqueeze(0)
            t = t.to(dtype) / 255.0
            ph = max(minimum, math.ceil(th / mult) * mult) - th
            pw = max(minimum, math.ceil(tw / mult) * mult) - tw
            if ph or pw:
                mode = "reflect" if ph < th and pw < tw else "replicate"
                t = F.pad(t, (0, pw, 0, ph), mode=mode)
            with torch.inference_mode():
                out = model(t)
            out = out[:, :, : th * s, : tw * s]
            oy0, oy1 = round(y0 * out_scale), round((y0 + th) * out_scale)
            ox0, ox1 = round(x0 * out_scale), round((x0 + tw) * out_scale)
            if (oy1 - oy0, ox1 - ox0) != (th * s, tw * s):
                out = F.interpolate(out.float(), size=(oy1 - oy0, ox1 - ox0), mode="bicubic", antialias=True, align_corners=False)
            arr = out[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
            del out, t
            ov = round(overlap * out_scale)
            wgt = _tile_weight(
                arr.shape[0], arr.shape[1], ov, ov,
                top=y0 > 0, bottom=y0 + th < h, left=x0 > 0, right=x0 + tw < w,
            )[..., None]
            canvas[oy0:oy1, ox0:ox1] += arr * wgt
            weight[oy0:oy1, ox0:ox1] += wgt
            done += 1
            if progress:
                progress(done, total)
    canvas /= np.maximum(weight, 1e-6)
    return (canvas * 255.0 + 0.5).clip(0, 255).astype(np.uint8)


class TiledUpscaler:
    """Runs a full upscale plan with OOM recovery and CPU fallback."""

    def __init__(self, model_provider: Callable[[str], Any], opts: UpscaleOptions):
        # model_provider(device) returns the spandrel descriptor on that device
        self.get_model = model_provider
        self.opts = opts
        self.used_device: str | None = None
        self.used_tile: int | None = None
        self.retries: list[str] = []

    def _device(self) -> str:
        if self.opts.device == "cpu" or not torch.cuda.is_available():
            return "cpu"
        return "cuda"

    def upscale(
        self,
        img: Image.Image,
        out_w: int,
        out_h: int,
        progress: ProgressFn | None = None,
        check: Callable[[], None] | None = None,
    ) -> Image.Image:
        alpha = img.getchannel("A") if img.mode == "RGBA" else None
        rgb = np.asarray(img.convert("RGB"))
        device = self._device()
        model = self.get_model(device)
        passes = plan_passes(rgb.shape[1], out_w, model.scale)
        # A later pass with a fractional factor (e.g. 2048 -> 3840 with a 4x model) would run
        # the network on the whole intermediate and throw most of it away. Instead the
        # intermediate is first resized to target/scale and gets one full-scale pass: several
        # times less compute, and fewer artefacts from re-upscaling upscaler output.
        s = model.scale
        if len(passes) > 1 and passes[-1] < s:
            passes[-1] = float(s)
        # weight progress by the compute (input pixels) of each pass
        sizes, cur_w = [], float(rgb.shape[1])
        for i, p in enumerate(passes):
            if i == len(passes) - 1 and len(passes) > 1:
                cur_w = out_w / s
            sizes.append(cur_w**2)
            cur_w *= p
        tot = sum(sizes)
        offsets = [sum(sizes[:i]) / tot for i in range(len(sizes))]
        cur = rgb
        for i, scale in enumerate(passes):
            label = f"Pass {i + 1}/{len(passes)}"
            if i == len(passes) - 1 and i > 0:
                pre_w, pre_h = max(1, round(out_w / s)), max(1, round(out_h / s))
                if (pre_w, pre_h) != (cur.shape[1], cur.shape[0]):
                    cur = np.asarray(Image.fromarray(cur).resize((pre_w, pre_h), Image.Resampling.LANCZOS))

            def prog(d: int, n: int, i: int = i, label: str = label) -> None:
                if progress:
                    progress(offsets[i] + sizes[i] / tot * d / n, f"{label}: tile {d}/{n}")

            cur, device, model = self.run_pass(model, cur, scale, device, prog, check)
        out = Image.fromarray(cur)
        if out.size != (out_w, out_h):
            out = out.resize((out_w, out_h), Image.Resampling.LANCZOS)
        if alpha is not None:
            out.putalpha(alpha.resize((out_w, out_h), Image.Resampling.LANCZOS))
        return out

    def run_pass(self, model, cur, scale, device, prog, check):
        heavy = model.architecture.name not in ("RealESRGAN Compact", "SRVGGNetCompact", "Compact")
        tile = self.opts.tile or auto_tile_size(device, model.scale, heavy)
        while True:
            half = device == "cuda" and self.opts.half and model.supports_half
            try:
                t0 = time.time()
                if device == "cuda":
                    model = model.half() if half else model.float()
                out = run_tiled(
                    model, cur, scale, tile=tile, overlap=self.opts.overlap,
                    device=device, half=half, progress=prog, check=check,
                )
                log.info("SR pass x%.3f on %s tile=%d in %.1fs", scale, device, tile, time.time() - t0)
                self.used_device, self.used_tile = device, tile
                return out, device, model
            except JobCancelled:
                raise
            except Exception as e:  # noqa: BLE001
                if not is_oom(e) or device == "cpu":
                    raise
                free_memory()
                if tile > MIN_TILE:
                    tile = max(MIN_TILE, tile // 2)
                    self.retries.append(f"GPU out of memory; retrying with {tile}px tiles")
                    log.warning(self.retries[-1])
                    continue
                if not self.opts.cpu_fallback:
                    raise UserFacingError(
                        "The GPU ran out of memory even with the smallest tiles. Enable CPU fallback or free GPU memory."
                    ) from e
                self.retries.append("GPU out of memory at minimum tile size; falling back to CPU")
                log.warning(self.retries[-1])
                device = "cpu"
                model = self.get_model("cpu").float()
                tile = auto_tile_size("cpu", model.scale)

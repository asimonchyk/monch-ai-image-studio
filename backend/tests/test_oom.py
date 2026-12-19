"""OOM recovery of the tiled upscaler (needs a CUDA device; skipped otherwise)."""

from __future__ import annotations

import pytest
import torch
from PIL import Image

from app.engine.upscale import TiledUpscaler, UpscaleOptions

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class OomAbove:
    """Wraps a spandrel descriptor; raises CUDA OOM for tiles larger than ``limit`` on the GPU."""

    def __init__(self, desc, limit: int):
        self.desc, self.limit, self.calls = desc, limit, []

    def __getattr__(self, k):
        return getattr(self.desc, k)

    def to(self, d):
        self.desc.to(d)
        return self

    def half(self):
        self.desc.half()
        return self

    def float(self):
        self.desc.float()
        return self

    def __call__(self, t):
        self.calls.append(t.shape[-1])
        if t.is_cuda and max(t.shape[-2:]) > self.limit:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB (injected)")
        return self.desc(t)


def _desc():
    from spandrel import ModelLoader
    from spandrel.architectures.Compact.__arch.SRVGG import SRVGGNetCompact

    torch.manual_seed(0)
    return ModelLoader().load_from_state_dict(SRVGGNetCompact(num_feat=8, num_conv=2, upscale=2).state_dict()).eval()


def test_oom_halves_tile_size():
    wrapped = OomAbove(_desc(), limit=100)
    up = TiledUpscaler(lambda dev: wrapped.to(dev), UpscaleOptions(tile=400, overlap=16, device="cuda", half=False))
    out = up.upscale(Image.new("RGB", (300, 200), (90, 120, 150)), 600, 400)
    assert out.size == (600, 400)
    assert up.used_device == "cuda" and up.used_tile == 100
    assert any("retrying with 200px" in r for r in up.retries)


def test_oom_falls_back_to_cpu():
    wrapped = OomAbove(_desc(), limit=0)  # every GPU call fails
    up = TiledUpscaler(lambda dev: wrapped.to(dev), UpscaleOptions(tile=128, overlap=16, device="cuda", half=False, cpu_fallback=True))
    out = up.upscale(Image.new("RGB", (160, 120), (10, 200, 30)), 320, 240)
    assert out.size == (320, 240)
    assert up.used_device == "cpu"
    assert any("falling back to CPU" in r for r in up.retries)


def test_oom_without_fallback_is_a_clear_error():
    from app.jobs import UserFacingError

    wrapped = OomAbove(_desc(), limit=0)
    up = TiledUpscaler(lambda dev: wrapped.to(dev), UpscaleOptions(tile=64, overlap=8, device="cuda", half=False, cpu_fallback=False))
    with pytest.raises(UserFacingError, match="smallest tiles"):
        up.upscale(Image.new("RGB", (100, 100)), 200, 200)

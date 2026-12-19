"""Cheap live previews: project latents to RGB with a linear map (no VAE decode)."""

from __future__ import annotations

import base64
import io

import torch
from PIL import Image

# Linear latent->RGB approximations (community-derived factors).
_FACTORS = {
    "sd15": (
        [[0.3512, 0.2297, 0.3227], [0.3250, 0.4974, 0.2350], [-0.2829, 0.1762, 0.2721], [-0.2120, -0.2616, -0.7177]],
        [0.0, 0.0, 0.0],
    ),
    "sdxl": (
        [[0.3651, 0.4232, 0.4341], [-0.2533, -0.0042, 0.1068], [0.1076, 0.1111, -0.0362], [-0.3165, -0.2492, -0.2188]],
        [0.1084, -0.0175, -0.0011],
    ),
}


def latents_to_preview(latents: torch.Tensor, family: str, max_side: int = 256) -> str | None:
    fam = "sdxl" if family.startswith("sdxl") else "sd15" if family.startswith(("sd15", "sd2")) else None
    if fam is None or latents.ndim != 4 or latents.shape[1] != 4:
        return None
    factors, bias = _FACTORS[fam]
    lat = latents[0].detach().float().cpu()
    f = torch.tensor(factors)
    rgb = torch.einsum("chw,cr->hwr", lat, f) + torch.tensor(bias)
    rgb = ((rgb + 1) / 2).clamp(0, 1).mul(255).byte().numpy()
    img = Image.fromarray(rgb)
    scale = max_side / max(img.size)
    img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=70)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def image_to_data_url(img: Image.Image, max_side: int = 384) -> str:
    img = img.copy()
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=75)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

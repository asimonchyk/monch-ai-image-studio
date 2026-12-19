"""Test fixtures.

Tests run against a temporary data directory. Upscaling tests use a tiny,
randomly initialised SRVGGNetCompact network saved as a real .pth checkpoint, so
the full path (spandrel loading, tiling, blending, saving) runs real inference
on the CPU without downloading anything. Diffusion tests that need Stable
Diffusion weights are skipped unless STUDIO_TEST_SD_DIR points at an installed
SD 1.5 (diffusers folder).
"""

from __future__ import annotations

import io
import os
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

os.environ["STUDIO_FORCE_CPU"] = "1"  # deterministic and runs on any CI box


def _make_compact_model(path: Path, scale: int = 2) -> None:
    from spandrel.architectures.Compact.__arch.SRVGG import SRVGGNetCompact

    torch.manual_seed(0)
    net = SRVGGNetCompact(num_feat=8, num_conv=2, upscale=scale)
    torch.save({"params": net.state_dict()}, path)


@pytest.fixture()
def data_dir(tmp_path: Path) -> Path:
    return tmp_path / "data"


@pytest.fixture()
def client(data_dir: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("STUDIO_DATA_DIR", str(data_dir))
    from app.config import Settings
    from app.main import create_app

    settings = Settings(data_dir=data_dir, frontend_dist=None)
    settings.ensure_dirs()
    _make_compact_model(settings.models_dir / "upscalers" / "tiny-compact-x2.pth", scale=2)
    sd_dir = os.environ.get("STUDIO_TEST_SD_DIR")
    if sd_dir:
        (settings.models_dir / "diffusion" / "sd15").symlink_to(Path(sd_dir).resolve(), target_is_directory=True)
    app = create_app(settings)
    with TestClient(app) as c:
        yield c


def png_bytes(w: int = 96, h: int = 64, mode: str = "RGB") -> bytes:
    rng = np.random.default_rng(1)
    arr = rng.integers(0, 255, (h, w, 4 if mode == "RGBA" else 3), dtype=np.uint8)
    # add some structure so filters have something to do
    arr[h // 4 : h // 2, w // 4 : w // 2] = 200
    buf = io.BytesIO()
    Image.fromarray(arr, mode).save(buf, format="PNG")
    return buf.getvalue()


def upload(client: TestClient, data: bytes | None = None, name: str = "test.png") -> dict:
    r = client.post("/api/uploads", files={"file": (name, data or png_bytes(), "image/png")})
    assert r.status_code == 201, r.text
    return r.json()


def wait_job(client: TestClient, job_id: str, timeout: float = 120) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("completed", "failed", "cancelled"):
            return j
        time.sleep(0.1)
    raise AssertionError(f"job {job_id} did not finish")

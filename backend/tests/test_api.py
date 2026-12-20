from __future__ import annotations

import io
import os
import zipfile

import numpy as np
import pytest
from PIL import Image

from .conftest import png_bytes, upload, wait_job


def test_health_and_system(client):
    assert client.get("/api/health").json()["ok"] is True
    info = client.get("/api/system/info").json()
    assert info["telemetry"] is False
    assert info["profile"]["device"] == "cpu"  # forced in tests
    gpu = client.get("/api/system/gpu").json()
    assert "available" in gpu and "current_job" in gpu


def test_models_listing_and_download_requires_approval(client):
    r = client.get("/api/models").json()
    ids = {m["id"] for m in r["installed"]}
    assert "tiny-compact-x2" in ids
    assert any(c["id"] == "sd15" for c in r["catalog"])
    for c in r["catalog"]:
        assert c["compatibility"]["level"] in ("compatible", "limited", "incompatible")
    # no download without explicit confirmation
    resp = client.post("/api/models/sd15/download", json={})
    assert resp.status_code == 400
    assert "approval" in resp.json()["detail"]
    assert client.get("/api/jobs?active=true").json()["jobs"] == []


def test_upload_validation(client):
    rec = upload(client)
    assert rec["kind"] == "upload" and rec["width"] == 96 and rec["height"] == 64
    # original bytes preserved
    orig = client.get(f"/api/images/{rec['id']}/file?original=1")
    assert orig.status_code == 200 and orig.content == png_bytes()
    bad = client.post("/api/uploads", files={"file": ("x.png", b"not an image", "image/png")})
    assert bad.status_code == 400
    exe = client.post("/api/uploads", files={"file": ("x.exe", png_bytes(), "application/octet-stream")})
    assert exe.status_code == 400


def test_upscale_real_inference_factor(client):
    rec = upload(client)
    r = client.post("/api/upscale", json={"image_id": rec["id"], "mode": "factor", "factor": 2, "tile_size": 64, "tile_overlap": 16})
    assert r.status_code == 202, r.text
    job = wait_job(client, r.json()["job_id"])
    assert job["status"] == "completed", job["error"]
    out = job["result"]["images"][0]
    assert (out["width"], out["height"]) == (192, 128)
    assert out["parent_id"] == rec["id"]
    img = Image.open(io.BytesIO(client.get(f"/api/images/{out['id']}/file").content))
    assert img.size == (192, 128)
    assert np.asarray(img).std() > 1  # not a blank canvas


def test_upscale_multi_pass_to_resolution(client):
    rec = upload(client, png_bytes(60, 40))
    # 2K target from 60px with a 2x model -> several passes + exact final size
    r = client.post("/api/upscale", json={"image_id": rec["id"], "mode": "resolution", "target": "2k", "tile_size": 128})
    job = wait_job(client, r.json()["job_id"], timeout=300)
    assert job["status"] == "completed", job["error"]
    out = job["result"]["images"][0]
    assert out["width"] == 2048 and out["height"] == round(40 * 2048 / 60)


def test_upscale_rejects_bad_requests(client):
    rec = upload(client)
    assert client.post("/api/upscale", json={"image_id": "nope", "factor": 2}).status_code == 404
    assert client.post("/api/upscale", json={"image_id": rec["id"], "factor": 0.5}).status_code == 422
    assert client.post("/api/upscale", json={"image_id": rec["id"], "model_id": "missing"}).status_code == 400


def test_tiled_matches_untiled():
    """Seam check: tiled output must be close to a single-tile pass."""
    import torch
    from spandrel import ModelLoader
    from spandrel.architectures.Compact.__arch.SRVGG import SRVGGNetCompact

    from app.engine.upscale import run_tiled

    torch.manual_seed(0)
    net = SRVGGNetCompact(num_feat=8, num_conv=2, upscale=2)
    desc = ModelLoader().load_from_state_dict(net.state_dict()).eval()
    img = np.asarray(Image.open(io.BytesIO(png_bytes(160, 120))))
    full = run_tiled(desc, img, 2.0, tile=512, overlap=0, device="cpu", half=False).astype(int)
    tiled = run_tiled(desc, img, 2.0, tile=64, overlap=16, device="cpu", half=False).astype(int)
    assert full.shape == tiled.shape == (240, 320, 3)
    assert np.abs(full - tiled).mean() < 2.0


def test_enhance_classical_ops(client):
    rec = upload(client)
    ops = {
        "denoise": {"enabled": True, "strength": 0.5},
        "color": {"enabled": True, "strength": 0.5},
        "contrast": {"enabled": True, "auto": True, "contrast": 0.1},
        "texture": {"enabled": True, "strength": 0.3},
        "sharpen": {"enabled": True, "amount": 0.5},
    }
    r = client.post("/api/enhance", json={"image_id": rec["id"], "operations": ops})
    job = wait_job(client, r.json()["job_id"])
    assert job["status"] == "completed", job["error"]
    assert len(job["result"]["applied"]) == 5
    # nothing enabled -> 400
    assert client.post("/api/enhance", json={"image_id": rec["id"], "operations": {}}).status_code == 400


def test_enhance_detail_recovery_uses_sr_model(client):
    rec = upload(client)
    r = client.post("/api/enhance", json={"image_id": rec["id"], "operations": {"detail": {"enabled": True, "strength": 1.0}}})
    job = wait_job(client, r.json()["job_id"])
    assert job["status"] == "completed", job["error"]
    out = job["result"]["images"][0]
    assert (out["width"], out["height"]) == (96, 64)


def test_generate_validation_and_missing_model(client):
    assert client.post("/api/generate", json={"prompt": ""}).status_code == 422
    assert client.post("/api/generate", json={"prompt": "x", "width": 500}).status_code == 422
    if not os.environ.get("STUDIO_TEST_SD_DIR"):
        r = client.post("/api/generate", json={"prompt": "a cat"})
        assert r.status_code == 400
        assert "Model Manager" in r.json()["detail"]


def test_img2img_validation(client):
    rec = upload(client)
    r = client.post("/api/img2img", json={"image_id": rec["id"], "mode": "inpaint", "prompt": "x"})
    assert r.status_code == 400  # no model, or no mask
    assert client.post("/api/img2img", json={"image_id": rec["id"], "mode": "nonsense"}).status_code == 422


def test_jobs_cancel_and_404(client):
    assert client.get("/api/jobs/doesnotexist").status_code == 404
    rec = upload(client, png_bytes(200, 200))
    r1 = client.post("/api/upscale", json={"image_id": rec["id"], "factor": 8, "tile_size": 64})
    r2 = client.post("/api/upscale", json={"image_id": rec["id"], "factor": 2})
    j2 = r2.json()["job_id"]
    client.post(f"/api/jobs/{j2}/cancel")
    client.post(f"/api/jobs/{r1.json()['job_id']}/cancel")
    assert wait_job(client, j2)["status"] == "cancelled"
    assert wait_job(client, r1.json()["job_id"])["status"] in ("cancelled", "completed")


def test_history_search_favorite_export_delete(client):
    a = upload(client, name="sunset.png")
    upload(client, name="forest.png")
    h = client.get("/api/history?q=sunset").json()
    assert h["total"] == 1 and h["items"][0]["id"] == a["id"]
    assert client.patch(f"/api/history/{a['id']}", json={"favorite": True}).json()["favorite"] is True
    assert client.get("/api/history?favorite=true").json()["total"] == 1
    z = client.post("/api/history/export", json={"ids": [a["id"]]})
    assert z.status_code == 200
    names = zipfile.ZipFile(io.BytesIO(z.content)).namelist()
    assert "metadata.json" in names and len(names) == 2
    assert client.delete(f"/api/history/{a['id']}").status_code == 200
    assert client.get(f"/api/images/{a['id']}").status_code == 404


def test_settings_roundtrip(client):
    r = client.put("/api/settings", json={"tile_size": 192, "precision": "fp32"}).json()
    assert r["preferences"]["tile_size"] == 192
    assert client.put("/api/settings", json={"tile_size": -5}).status_code == 422


def test_path_traversal_blocked(client, data_dir):
    from app.storage import StorageError, safe_path

    with pytest.raises(StorageError):
        safe_path(data_dir, "../../etc/passwd")
    r = client.post("/api/models/import-path", json={"path": "/etc/passwd", "kind": "upscaler"})
    assert r.status_code == 400


def test_import_upscaler_upload(client, tmp_path):
    from .conftest import _make_compact_model

    p = tmp_path / "MyModel_x2.pth"
    _make_compact_model(p)
    r = client.post("/api/models/import", files={"file": (p.name, p.read_bytes())}, data={"kind": "upscaler"})
    assert r.status_code == 201, r.text
    assert r.json()["scale"] == 2
    junk = client.post("/api/models/import", files={"file": ("junk.pth", b"garbage")}, data={"kind": "upscaler"})
    assert junk.status_code == 400


@pytest.mark.skipif(not os.environ.get("STUDIO_TEST_SD_DIR"), reason="set STUDIO_TEST_SD_DIR to an SD 1.5 folder")
def test_generate_real_sd15(client):
    r = client.post("/api/generate", json={"prompt": "a red apple on a table", "steps": 4, "width": 256, "height": 256, "seed": 3})
    assert r.status_code == 202, r.text
    job = wait_job(client, r.json()["job_id"], timeout=900)
    assert job["status"] == "completed", job["error"]
    assert job["result"]["images"][0]["seed"] == 3


def _data_url(img: Image.Image) -> str:
    import base64

    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def test_decode_mask_opaque_canvas_export_keeps_black_areas():
    """The editor exports an opaque RGBA PNG (black = keep, white = repaint)."""
    from app.services import decode_mask

    m = Image.new("RGBA", (64, 32), (0, 0, 0, 255))
    m.paste((255, 255, 255, 255), (0, 0, 16, 32))
    out = np.asarray(decode_mask(_data_url(m)))
    assert out[:, :16].min() == 255
    assert out[:, 16:].max() == 0


def test_decode_mask_strokes_on_transparent_background():
    from app.services import decode_mask

    m = Image.new("RGBA", (64, 32), (0, 0, 0, 0))
    m.paste((242, 165, 65, 255), (40, 0, 64, 32))  # orange brush strokes
    out = np.asarray(decode_mask(_data_url(m)))
    assert out[:, 40:].min() == 255
    assert out[:, :40].max() == 0

"""Model catalog, installed-model inventory, downloads and imports.

Nothing is ever downloaded automatically: ``download`` is only reachable from
the explicit ``POST /api/models/{id}/download`` endpoint, which requires the
request to carry ``confirm: true`` (the UI shows size and licence first).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .config import Settings
from .jobs import JobContext, UserFacingError

log = logging.getLogger("studio.models")

KIND_DIRS = {"diffusion": "diffusion", "upscaler": "upscalers", "face": "face"}
DIFFUSION_EXT = {".safetensors", ".ckpt"}
WEIGHT_EXT = {".pth", ".pt", ".safetensors", ".ckpt", ".onnx", ".bin"}

SD15_FP16_FILES = [
    "model_index.json",
    "scheduler/*",
    "tokenizer/*",
    "feature_extractor/*",
    "text_encoder/config.json",
    "text_encoder/model.fp16.safetensors",
    "unet/config.json",
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.fp16.safetensors",
]


@dataclass
class CatalogEntry:
    id: str
    name: str
    kind: str  # diffusion | upscaler | face
    family: str  # sd15 | sd15-inpaint | sdxl | flux | qwen-image | sr | gfpgan | codeformer | yunet
    description: str
    size_bytes: int
    vram_min_gb: float
    vram_rec_gb: float
    license: str
    source: dict[str, Any]
    scale: int | None = None
    tags: list[str] = field(default_factory=list)
    homepage: str | None = None


CATALOG: list[CatalogEntry] = [
    CatalogEntry(
        id="sd15",
        name="Stable Diffusion 1.5",
        kind="diffusion",
        family="sd15",
        description="The reference SD 1.5 model (FP16 weights, no safety checker). Best choice for 4-8 GB GPUs.",
        size_bytes=2_140_000_000,
        vram_min_gb=2.5,
        vram_rec_gb=4,
        license="CreativeML Open RAIL-M",
        source={"type": "hf", "repo": "stable-diffusion-v1-5/stable-diffusion-v1-5", "allow_patterns": SD15_FP16_FILES},
        tags=["text-to-image", "img2img", "inpaint (legacy)"],
        homepage="https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5",
    ),
    CatalogEntry(
        id="sd15-inpainting",
        name="Stable Diffusion 1.5 Inpainting",
        kind="diffusion",
        family="sd15-inpaint",
        description="Dedicated 9-channel inpainting model: much cleaner inpainting and outpainting than the base model.",
        size_bytes=2_140_000_000,
        vram_min_gb=2.5,
        vram_rec_gb=4,
        license="CreativeML Open RAIL-M",
        source={"type": "hf", "repo": "stable-diffusion-v1-5/stable-diffusion-inpainting", "allow_patterns": SD15_FP16_FILES},
        tags=["inpaint", "outpaint"],
        homepage="https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting",
    ),
    CatalogEntry(
        id="sdxl-base",
        name="Stable Diffusion XL 1.0 Base",
        kind="diffusion",
        family="sdxl",
        description="Higher quality 1024px model. On 6 GB it runs with model CPU offload (slow); 10 GB+ recommended.",
        size_bytes=7_000_000_000,
        vram_min_gb=6,
        vram_rec_gb=10,
        license="CreativeML Open RAIL++-M",
        source={
            "type": "hf",
            "repo": "stabilityai/stable-diffusion-xl-base-1.0",
            "allow_patterns": [
                "model_index.json",
                "scheduler/*",
                "tokenizer/*",
                "tokenizer_2/*",
                "text_encoder/config.json",
                "text_encoder/model.fp16.safetensors",
                "text_encoder_2/config.json",
                "text_encoder_2/model.fp16.safetensors",
                "unet/config.json",
                "unet/diffusion_pytorch_model.fp16.safetensors",
                "vae/config.json",
                "vae/diffusion_pytorch_model.fp16.safetensors",
            ],
        },
        tags=["text-to-image", "img2img", "1024px"],
        homepage="https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0",
    ),
    CatalogEntry(
        id="flux1-schnell",
        name="FLUX.1 [schnell]",
        kind="diffusion",
        family="flux",
        description="12B-parameter fast model (4 steps). Needs a 16 GB+ GPU and 32 GB+ RAM; not usable on 6 GB.",
        size_bytes=34_000_000_000,
        vram_min_gb=16,
        vram_rec_gb=24,
        license="Apache-2.0",
        source={"type": "hf", "repo": "black-forest-labs/FLUX.1-schnell", "allow_patterns": None},
        tags=["text-to-image", "future"],
        homepage="https://huggingface.co/black-forest-labs/FLUX.1-schnell",
    ),
    CatalogEntry(
        id="qwen-image",
        name="Qwen-Image",
        kind="diffusion",
        family="qwen-image",
        description="20B multimodal diffusion model with strong text rendering. Needs a 24 GB+ GPU.",
        size_bytes=57_000_000_000,
        vram_min_gb=24,
        vram_rec_gb=40,
        license="Apache-2.0",
        source={"type": "hf", "repo": "Qwen/Qwen-Image", "allow_patterns": None},
        tags=["text-to-image", "future"],
        homepage="https://huggingface.co/Qwen/Qwen-Image",
    ),
    CatalogEntry(
        id="realesrgan-x4plus",
        name="Real-ESRGAN x4plus",
        kind="upscaler",
        family="sr",
        scale=4,
        description="General-purpose 4x photo upscaler. The default choice.",
        size_bytes=67_040_989,
        vram_min_gb=1,
        vram_rec_gb=2,
        license="BSD-3-Clause",
        source={"type": "url", "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth", "filename": "RealESRGAN_x4plus.pth"},
        tags=["photo", "4x"],
        homepage="https://github.com/xinntao/Real-ESRGAN",
    ),
    CatalogEntry(
        id="realesrgan-x2plus",
        name="Real-ESRGAN x2plus",
        kind="upscaler",
        family="sr",
        scale=2,
        description="2x photo upscaler; faster and more faithful for 2x jobs.",
        size_bytes=67_061_725,
        vram_min_gb=1,
        vram_rec_gb=2,
        license="BSD-3-Clause",
        source={"type": "url", "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth", "filename": "RealESRGAN_x2plus.pth"},
        tags=["photo", "2x"],
        homepage="https://github.com/xinntao/Real-ESRGAN",
    ),
    CatalogEntry(
        id="4x-ultrasharp",
        name="4x-UltraSharp",
        kind="upscaler",
        family="sr",
        scale=4,
        description="ESRGAN model tuned for crisp detail; popular for AI-generated images.",
        size_bytes=66_961_958,
        vram_min_gb=1,
        vram_rec_gb=2,
        license="CC BY-NC-SA 4.0",
        source={"type": "url", "url": "https://huggingface.co/Kim2091/UltraSharp/resolve/main/4x-UltraSharp.pth", "filename": "4x-UltraSharp.pth"},
        tags=["detail", "4x"],
        homepage="https://huggingface.co/Kim2091/UltraSharp",
    ),
    CatalogEntry(
        id="realesr-general-x4v3",
        name="Real-ESRGAN General v3 (compact)",
        kind="upscaler",
        family="sr",
        scale=4,
        description="Small, fast 4x model (5 MB). Good for CPU fallback and detail recovery.",
        size_bytes=4_885_111,
        vram_min_gb=0.5,
        vram_rec_gb=1,
        license="BSD-3-Clause",
        source={"type": "url", "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth", "filename": "realesr-general-x4v3.pth"},
        tags=["fast", "4x"],
        homepage="https://github.com/xinntao/Real-ESRGAN",
    ),
    CatalogEntry(
        id="realesrgan-x4plus-anime",
        name="Real-ESRGAN x4plus Anime 6B",
        kind="upscaler",
        family="sr",
        scale=4,
        description="4x model for anime and illustrations.",
        size_bytes=17_938_799,
        vram_min_gb=0.5,
        vram_rec_gb=1,
        license="BSD-3-Clause",
        source={"type": "url", "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth", "filename": "RealESRGAN_x4plus_anime_6B.pth"},
        tags=["anime", "4x"],
        homepage="https://github.com/xinntao/Real-ESRGAN",
    ),
    CatalogEntry(
        id="gfpgan-v1.4",
        name="GFPGAN v1.4",
        kind="face",
        family="gfpgan",
        description="Face restoration. Natural results; works well after upscaling.",
        size_bytes=348_632_874,
        vram_min_gb=1,
        vram_rec_gb=2,
        license="Apache-2.0 (code); see project for weights",
        source={"type": "url", "url": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth", "filename": "GFPGANv1.4.pth"},
        tags=["faces"],
        homepage="https://github.com/TencentARC/GFPGAN",
    ),
    CatalogEntry(
        id="codeformer",
        name="CodeFormer",
        kind="face",
        family="codeformer",
        description="Face restoration with a fidelity/quality trade-off. Non-commercial licence.",
        size_bytes=376_637_898,
        vram_min_gb=1,
        vram_rec_gb=2,
        license="S-Lab License 1.0 (non-commercial)",
        source={"type": "url", "url": "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth", "filename": "codeformer.pth"},
        tags=["faces"],
        homepage="https://github.com/sczhou/CodeFormer",
    ),
    CatalogEntry(
        id="yunet-face-detector",
        name="YuNet face detector",
        kind="face",
        family="yunet",
        description="Tiny (230 KB) face + landmark detector used to align faces for restoration. Without it a basic detector is used.",
        size_bytes=232_589,
        vram_min_gb=0,
        vram_rec_gb=0,
        license="MIT",
        source={"type": "url", "url": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx", "filename": "face_detection_yunet_2023mar.onnx"},
        tags=["detector"],
        homepage="https://github.com/opencv/opencv_zoo",
    ),
]
CATALOG_BY_ID = {c.id: c for c in CATALOG}


def slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9._-]+", "-", name).strip("-").lower()
    return s[:80] or "model"


def dir_size(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


class ModelRegistry:
    """Tracks installed models in ``<models_dir>/manifest.json``."""

    def __init__(self, settings: Settings):
        self.s = settings
        self.manifest_path = settings.models_dir / "manifest.json"
        self._lock = threading.RLock()
        self._manifest: dict[str, dict[str, Any]] = {}
        self._load()
        self.rescan()

    # ---- manifest -----------------------------------------------------------
    def _load(self) -> None:
        if self.manifest_path.is_file():
            try:
                self._manifest = json.loads(self.manifest_path.read_text())
            except json.JSONDecodeError:
                log.error("models manifest is corrupt; rebuilding from disk")
                self._manifest = {}

    def _save(self) -> None:
        tmp = self.manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._manifest, indent=2))
        tmp.replace(self.manifest_path)

    def rescan(self) -> None:
        """Drop entries whose files vanished; register files placed by hand."""
        with self._lock:
            for mid, m in list(self._manifest.items()):
                if not (self.s.root / m["path"]).exists():
                    del self._manifest[mid]
            known = {m["path"] for m in self._manifest.values()}
            for kind, sub in KIND_DIRS.items():
                base = self.s.models_dir / sub
                if not base.is_dir():
                    continue
                for p in sorted(base.iterdir()):
                    rel = str(p.relative_to(self.s.root))
                    if rel in known or p.name.startswith((".", "_")) or p.suffix in (".part", ".tmp"):
                        continue
                    entry = self._describe_path(p, kind)
                    if entry:
                        self._manifest[entry["id"]] = entry
            self._save()

    def _describe_path(self, p: Path, kind: str) -> dict[str, Any] | None:
        catalog = next(
            (c for c in CATALOG if c.kind == kind and (p.name == c.id or p.name == c.source.get("filename"))), None
        )
        if kind == "diffusion":
            if p.is_dir() and (p / "model_index.json").is_file():
                family = catalog.family if catalog else detect_diffusers_family(p)
                fmt = "diffusers"
            elif p.is_file() and p.suffix in DIFFUSION_EXT:
                family = detect_checkpoint_family(p)
                fmt = "single_file"
            else:
                return None
        elif p.is_file() and p.suffix in WEIGHT_EXT:
            fmt = "file"
            if catalog:
                family = catalog.family
            elif kind == "face":
                low = p.name.lower()
                family = "codeformer" if "codeformer" in low else "yunet" if p.suffix == ".onnx" else "gfpgan"
            else:
                family = "sr"
        else:
            return None
        mid = catalog.id if catalog else slugify(p.stem if p.is_file() else p.name)
        if mid in self._manifest and not catalog:
            mid = f"{mid}-{int(time.time())}"
        return {
            "id": mid,
            "name": catalog.name if catalog else p.stem,
            "kind": kind,
            "family": family,
            "format": fmt,
            "path": str(p.relative_to(self.s.root)),
            "size_bytes": dir_size(p),
            "scale": catalog.scale if catalog else guess_scale(p.name),
            "source": "catalog" if catalog else "imported",
            "installed_at": time.time(),
        }

    # ---- queries ---------------------------------------------------------------
    def installed(self, kind: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            items = [dict(m) for m in self._manifest.values()]
        return [m for m in items if kind is None or m["kind"] == kind]

    def get(self, model_id: str) -> dict[str, Any] | None:
        with self._lock:
            m = self._manifest.get(model_id)
            return dict(m) if m else None

    def require(self, model_id: str | None, kind: str, family_prefix: str | None = None) -> dict[str, Any]:
        if model_id:
            m = self.get(model_id)
            if not m:
                raise UserFacingError(f"Model '{model_id}' is not installed. Install it from the Model Manager.")
            if m["kind"] != kind:
                raise UserFacingError(f"Model '{model_id}' is a {m['kind']} model, not a {kind} model.")
            return m
        candidates = [m for m in self.installed(kind) if m["family"] != "yunet"]
        if family_prefix:
            candidates = [m for m in candidates if m["family"].startswith(family_prefix)] or candidates
        if not candidates:
            label = {"diffusion": "image generation", "upscaler": "upscaling", "face": "face restoration"}[kind]
            raise UserFacingError(f"No {label} model is installed. Open the Model Manager and install one first.")
        return candidates[0]

    def abs_path(self, m: dict[str, Any]) -> Path:
        # normpath (not resolve): symlinks placed inside the models folder by the user
        # (e.g. models kept on another drive) are allowed; ".." escapes are not.
        p = Path(os.path.normpath(self.s.root / m["path"]))
        if not p.is_relative_to(self.s.models_dir.resolve()):
            raise UserFacingError("Model path is outside the models directory.")
        return p

    # ---- removal ---------------------------------------------------------------
    def remove(self, model_id: str) -> None:
        with self._lock:
            m = self._manifest.get(model_id)
            if not m:
                raise UserFacingError(f"Model '{model_id}' is not installed.")
            p = self.abs_path(m)
            if p.is_dir():
                shutil.rmtree(p)
            elif p.exists():
                p.unlink()
            del self._manifest[model_id]
            self._save()

    # ---- downloads ---------------------------------------------------------------
    def download(self, entry: CatalogEntry, ctx: JobContext) -> dict[str, Any]:
        dest_dir = self.s.models_dir / KIND_DIRS[entry.kind]
        src = entry.source
        ctx.progress(0.0, f"Downloading {entry.name}", stage="download")
        if src["type"] == "url":
            dest = dest_dir / src["filename"]
            _download_url(src["url"], dest, entry.size_bytes, ctx)
            path = dest
        elif src["type"] == "hf":
            path = dest_dir / entry.id
            _download_hf(src["repo"], path, src.get("allow_patterns"), entry.size_bytes, ctx)
        else:
            raise UserFacingError(f"Unknown source type {src['type']}")
        if entry.kind == "upscaler" or entry.family in ("gfpgan", "codeformer"):
            ctx.progress(0.99, "Verifying model file")
            verify_spandrel(path)
        with self._lock:
            rec = self._describe_path(path, entry.kind)
            assert rec
            self._manifest[rec["id"]] = rec
            self._save()
        return rec

    # ---- imports -------------------------------------------------------------------
    def import_file(self, src: Path, kind: str, name: str | None = None, move: bool = False) -> dict[str, Any]:
        if kind not in KIND_DIRS:
            raise UserFacingError("kind must be one of: diffusion, upscaler, face")
        ext = src.suffix.lower()
        allowed = DIFFUSION_EXT if kind == "diffusion" else WEIGHT_EXT
        if ext not in allowed:
            raise UserFacingError(f"'{ext}' files cannot be imported as {kind} models. Allowed: {', '.join(sorted(allowed))}")
        dest_dir = self.s.models_dir / KIND_DIRS[kind]
        stem = slugify(name or src.stem)
        dest = dest_dir / f"{stem}{ext}"
        if dest.exists():
            raise UserFacingError(f"A model file named '{dest.name}' already exists.")
        # validate before committing
        if kind == "diffusion":
            fam = detect_checkpoint_family(src)
            if fam == "unknown":
                raise UserFacingError("This file does not look like a Stable Diffusion checkpoint.")
        elif kind == "upscaler" or (kind == "face" and ext != ".onnx"):
            verify_spandrel(src)
        if move:
            shutil.move(str(src), dest)
        else:
            shutil.copy2(src, dest)
        with self._lock:
            rec = self._describe_path(dest, kind)
            if not rec:
                dest.unlink(missing_ok=True)
                raise UserFacingError("Unsupported model file.")
            if name:
                rec["name"] = name
            self._manifest[rec["id"]] = rec
            self._save()
        return rec

    def allowed_import_roots(self) -> list[Path]:
        return [self.s.inbox_dir.resolve(), *[p.expanduser().resolve() for p in self.s.import_dirs]]

    def inbox_files(self) -> list[dict[str, Any]]:
        out = []
        for root in self.allowed_import_roots():
            if not root.is_dir():
                continue
            for p in sorted(root.iterdir()):
                if p.is_file() and p.suffix.lower() in WEIGHT_EXT:
                    out.append({"path": str(p), "name": p.name, "size_bytes": p.stat().st_size, "guess_kind": guess_kind(p)})
        return out

    def resolve_import_path(self, path: str) -> Path:
        p = Path(path).expanduser().resolve()
        if not any(p.is_relative_to(r) for r in self.allowed_import_roots()):
            raise UserFacingError("Imports are only allowed from the models inbox folder or configured import_dirs.")
        if not p.is_file():
            raise UserFacingError("File not found.")
        return p


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def guess_scale(name: str) -> int | None:
    m = re.search(r"(?:^|[^0-9])([1-8])x|x([1-8])(?:[^0-9]|$)", name.lower())
    if m:
        return int(m.group(1) or m.group(2))
    return None


def guess_kind(p: Path) -> str:
    low = p.name.lower()
    if p.suffix.lower() in (".safetensors", ".ckpt") and p.stat().st_size > 1_000_000_000:
        return "diffusion"
    if any(k in low for k in ("gfpgan", "codeformer", "restoreformer", "yunet")):
        return "face"
    return "upscaler"


def detect_diffusers_family(p: Path) -> str:
    try:
        idx = json.loads((p / "model_index.json").read_text())
    except (OSError, json.JSONDecodeError):
        return "unknown"
    cls = idx.get("_class_name", "")
    if "XL" in cls:
        return "sdxl"
    if "Flux" in cls:
        return "flux"
    if "QwenImage" in cls:
        return "qwen-image"
    if "Inpaint" in cls:
        return "sd15-inpaint"
    try:
        unet = json.loads((p / "unet" / "config.json").read_text())
        if unet.get("in_channels") == 9:
            return "sd15-inpaint"
        if unet.get("cross_attention_dim") == 1024:
            return "sd2"
    except (OSError, json.JSONDecodeError):
        pass
    return "sd15"


def detect_checkpoint_family(p: Path) -> str:
    """Classify a single-file checkpoint by inspecting tensor names/shapes."""
    if p.suffix.lower() != ".safetensors":
        return "sd15"  # .ckpt cannot be inspected without unpickling; assume SD 1.5
    try:
        from safetensors import safe_open

        with safe_open(str(p), framework="pt") as f:
            keys = set(f.keys())
            if any(k.startswith("conditioner.embedders.1") for k in keys):
                return "sdxl"
            if any(k.startswith(("double_blocks.", "model.diffusion_model.double_blocks.")) for k in keys):
                return "flux"
            conv_in = "model.diffusion_model.input_blocks.0.0.weight"
            if conv_in in keys:
                shape = f.get_slice(conv_in).get_shape()
                if shape[1] == 9:
                    return "sd15-inpaint"
                ctx_key = "model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight"
                if ctx_key in keys and f.get_slice(ctx_key).get_shape()[1] == 1024:
                    return "sd2"
                return "sd15"
    except Exception as e:  # noqa: BLE001
        log.warning("could not inspect %s: %s", p, e)
    return "unknown"


def verify_spandrel(path: Path) -> None:
    from .engine.sr_models import load_spandrel

    try:
        load_spandrel(path, device="cpu")
    except UserFacingError:
        raise
    except Exception as e:  # noqa: BLE001
        raise UserFacingError(f"'{path.name}' is not a supported upscaling/restoration model: {e}") from e


def _download_url(url: str, dest: Path, expected: int, ctx: JobContext) -> None:
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "local-image-studio/0.1"})
    h = hashlib.sha256()
    done = 0
    try:
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
            total = int(r.headers.get("Content-Length") or expected or 0)
            last = 0.0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                h.update(chunk)
                done += len(chunk)
                if time.time() - last > 0.3:
                    last = time.time()
                    frac = done / total if total else 0
                    ctx.progress(frac * 0.98, f"Downloading {dest.name}: {done / 1e6:.0f} / {total / 1e6:.0f} MB")
        if total and done != total:
            raise UserFacingError(f"Download incomplete ({done} of {total} bytes). Please retry.")
        part.replace(dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def _download_hf(repo: str, dest: Path, allow_patterns: list[str] | None, expected: int, ctx: JobContext) -> None:
    # The hub client is imported with offline mode lifted only for this call.
    import huggingface_hub.constants as hfc
    from huggingface_hub import snapshot_download

    prev_offline = hfc.HF_HUB_OFFLINE
    hfc.HF_HUB_OFFLINE = False
    os.environ["HF_HUB_OFFLINE"] = "0"
    stop = threading.Event()
    part = dest.with_name(dest.name + ".part")

    def watch() -> None:
        while not stop.wait(0.5):
            # snapshot_download stages files under <local_dir>/.cache, so this counts partial files too
            size = dir_size(part) if part.exists() else 0
            frac = min(0.98, size / expected) if expected else 0
            try:
                ctx.progress(frac, f"Downloading {repo}: {size / 1e9:.2f} / {expected / 1e9:.2f} GB")
            except Exception:  # noqa: BLE001 - cancellation is checked in the main thread
                pass

    t = threading.Thread(target=watch, daemon=True)
    t.start()
    try:
        snapshot_download(repo_id=repo, local_dir=str(part), allow_patterns=allow_patterns, max_workers=4)
        ctx.check()
        shutil.rmtree(part / ".cache", ignore_errors=True)
        if dest.exists():
            shutil.rmtree(dest)
        part.replace(dest)
    except Exception as e:
        if ctx.cancelled:
            raise
        msg = str(e)
        if "401" in msg or "403" in msg or "gated" in msg.lower():
            raise UserFacingError(
                f"{repo} requires accepting its licence on huggingface.co. Download the files yourself and import them."
            ) from e
        raise UserFacingError(f"Download from Hugging Face failed: {msg[:300]}") from e
    finally:
        stop.set()
        hfc.HF_HUB_OFFLINE = prev_offline
        os.environ["HF_HUB_OFFLINE"] = "1"


def catalog_view(entry: CatalogEntry, vram_gb: float, installed: bool) -> dict[str, Any]:
    d = asdict(entry)
    d.pop("source")
    d["source_type"] = entry.source["type"]
    d["installed"] = installed
    d["compatibility"] = compatibility(entry.vram_min_gb, entry.vram_rec_gb, vram_gb, entry.kind)
    return d


def compatibility(vmin: float, vrec: float, vram_gb: float, kind: str) -> dict[str, str]:
    if vram_gb <= 0:
        if kind == "diffusion" and vmin > 3:
            return {"level": "incompatible", "note": "Needs a GPU."}
        return {"level": "limited", "note": "Runs on the CPU (slow)."}
    if vram_gb + 0.25 >= vrec:
        return {"level": "compatible", "note": f"Runs fully on your {vram_gb:.0f} GB GPU."}
    if vram_gb + 0.25 >= vmin:
        return {"level": "limited", "note": f"Runs with CPU offloading on {vram_gb:.0f} GB (slower); {vrec:.0f} GB recommended."}
    return {"level": "incompatible", "note": f"Needs at least {vmin:.0f} GB VRAM; you have {vram_gb:.0f} GB."}


ProgressFn = Callable[[float, str], None]

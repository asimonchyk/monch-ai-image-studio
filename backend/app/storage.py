"""Local image storage: validated uploads, outputs, thumbnails, safe paths.

Every file the API serves is looked up by database id and its path is checked
to lie inside the configured data directory, so a request can never read an
arbitrary file from disk.
"""

from __future__ import annotations

import io
import os
import time
import uuid
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, PngImagePlugin

from .config import Settings
from .db import Database

ALLOWED_UPLOAD_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
ALLOWED_FORMATS = {"PNG", "JPEG", "WEBP", "BMP", "TIFF", "MPO"}
THUMB_SIZE = 384


class StorageError(ValueError):
    """Raised for invalid user input (bad upload, unknown id, ...)."""


def new_id() -> str:
    return uuid.uuid4().hex


def safe_path(root: Path, candidate: str | Path) -> Path:
    """Resolve ``candidate`` and make sure it stays inside ``root``."""
    p = Path(candidate)
    if not p.is_absolute():
        p = root / p
    p = p.resolve()
    if not p.is_relative_to(root.resolve()):
        raise StorageError("Access outside the application data directory is not allowed.")
    return p


class Storage:
    def __init__(self, settings: Settings, db: Database):
        self.s = settings
        self.db = db
        Image.MAX_IMAGE_PIXELS = max(settings.max_input_pixels, settings.max_output_pixels) * 2

    # ---- uploads -----------------------------------------------------------
    def validate_upload(self, data: bytes, filename: str | None) -> Image.Image:
        ext = Path(filename or "").suffix.lower()
        if ext and ext not in ALLOWED_UPLOAD_EXT:
            raise StorageError(f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_UPLOAD_EXT))}.")
        if len(data) == 0:
            raise StorageError("The uploaded file is empty.")
        if len(data) > self.s.max_upload_mb * 1024 * 1024:
            raise StorageError(f"File is larger than the {self.s.max_upload_mb} MB upload limit.")
        try:
            probe = Image.open(io.BytesIO(data))
            fmt = probe.format
            probe.verify()  # structural check, catches truncated/corrupt files
        except Image.DecompressionBombError as e:
            raise StorageError("Image dimensions are too large.") from e
        except Exception as e:
            raise StorageError("The file is not a readable image.") from e
        if fmt not in ALLOWED_FORMATS:
            raise StorageError(f"Unsupported image format '{fmt}'.")
        img = Image.open(io.BytesIO(data))
        if img.width * img.height > self.s.max_input_pixels:
            raise StorageError(
                f"Image is {img.width}x{img.height}; the maximum input is {self.s.max_input_pixels:,} pixels."
            )
        img.load()
        img = ImageOps.exif_transpose(img)
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGBA" if "A" in img.getbands() or "transparency" in img.info else "RGB")
        return img

    def save_upload(self, data: bytes, filename: str | None) -> dict[str, Any]:
        img = self.validate_upload(data, filename)
        image_id = new_id()
        # The original bytes are preserved untouched (read-only) for provenance.
        ext = Path(filename or "").suffix.lower() or ".png"
        original = self.s.uploads_dir / f"{image_id}{ext}"
        original.write_bytes(data)
        os.chmod(original, 0o444)
        # A normalised PNG copy (EXIF orientation applied) is what pipelines read.
        work = self.s.uploads_dir / f"{image_id}.work.png"
        img.save(work, format="PNG")
        rec = self._record(
            image_id,
            kind="upload",
            path=work,
            img=img,
            original_name=Path(filename or "upload").name[:200],
            params={"original_file": original.name},
        )
        return rec

    # ---- outputs -----------------------------------------------------------
    def save_output(
        self,
        img: Image.Image,
        *,
        kind: str,
        parent_id: str | None = None,
        job_id: str | None = None,
        prompt: str | None = None,
        negative_prompt: str | None = None,
        model: str | None = None,
        seed: int | None = None,
        params: dict[str, Any] | None = None,
        embed_metadata: bool = True,
    ) -> dict[str, Any]:
        image_id = new_id()
        sub = self.s.images_dir / time.strftime("%Y-%m")
        sub.mkdir(parents=True, exist_ok=True)
        path = sub / f"{image_id}.png"
        pnginfo = None
        if embed_metadata:
            pnginfo = PngImagePlugin.PngInfo()
            if prompt:
                text = prompt
                if negative_prompt:
                    text += f"\nNegative prompt: {negative_prompt}"
                extras = {k: v for k, v in (params or {}).items() if isinstance(v, (str, int, float))}
                if seed is not None:
                    extras["seed"] = seed
                if model:
                    extras["model"] = model
                text += "\n" + ", ".join(f"{k}: {v}" for k, v in extras.items())
                pnginfo.add_text("parameters", text)
            pnginfo.add_text("Software", "Local AI Image Studio")
        # compress_level 4: big 8K PNGs save in seconds rather than a minute.
        img.save(path, format="PNG", pnginfo=pnginfo, compress_level=4)
        return self._record(
            image_id,
            kind=kind,
            path=path,
            img=img,
            parent_id=parent_id,
            job_id=job_id,
            prompt=prompt,
            negative_prompt=negative_prompt,
            model=model,
            seed=seed,
            params=params,
        )

    def _record(self, image_id: str, *, kind: str, path: Path, img: Image.Image, **extra: Any) -> dict[str, Any]:
        thumb = self.s.thumbs_dir / f"{image_id}.webp"
        t = img.copy()
        t.thumbnail((THUMB_SIZE, THUMB_SIZE), Image.Resampling.LANCZOS)
        if t.mode == "RGBA":
            bg = Image.new("RGB", t.size, (24, 24, 27))
            bg.paste(t, mask=t.split()[3])
            t = bg
        t.save(thumb, format="WEBP", quality=82)
        return self.db.insert_image(
            {
                "id": image_id,
                "kind": kind,
                "path": str(path.relative_to(self.s.root)),
                "thumb_path": str(thumb.relative_to(self.s.root)),
                "width": img.width,
                "height": img.height,
                "file_size": path.stat().st_size,
                **extra,
            }
        )

    # ---- lookup --------------------------------------------------------------
    def get(self, image_id: str) -> dict[str, Any]:
        rec = self.db.get_image(image_id)
        if not rec:
            raise StorageError(f"Image '{image_id}' was not found.")
        return rec

    def file_path(self, rec: dict[str, Any], which: str = "path") -> Path:
        p = safe_path(self.s.root, rec[which])
        if not p.is_file():
            raise StorageError("The image file is missing from disk.")
        return p

    def original_path(self, rec: dict[str, Any]) -> Path:
        orig = (rec.get("params") or {}).get("original_file")
        if rec["kind"] == "upload" and orig:
            p = safe_path(self.s.uploads_dir, orig)
            if p.is_file():
                return p
        return self.file_path(rec)

    def load(self, image_id: str, mode: str | None = "RGB") -> tuple[Image.Image, dict[str, Any]]:
        rec = self.get(image_id)
        img = Image.open(self.file_path(rec))
        img.load()
        if mode and img.mode != mode:
            img = img.convert(mode)
        return img, rec

    def delete(self, image_id: str) -> None:
        rec = self.get(image_id)
        for key in ("path", "thumb_path"):
            if rec.get(key):
                try:
                    safe_path(self.s.root, rec[key]).unlink(missing_ok=True)
                except StorageError:
                    pass
        orig = (rec.get("params") or {}).get("original_file")
        if rec["kind"] == "upload" and orig:
            p = safe_path(self.s.uploads_dir, orig)
            if p.exists():
                os.chmod(p, 0o644)
                p.unlink()
        self.db.delete_image(image_id)

    def lineage(self, image_id: str) -> dict[str, Any]:
        ancestors = []
        cur = self.db.get_image(image_id)
        seen = {image_id}
        while cur and cur.get("parent_id") and cur["parent_id"] not in seen:
            seen.add(cur["parent_id"])
            cur = self.db.get_image(cur["parent_id"])
            if cur:
                ancestors.append(cur)
        children, _ = self.db.list_images(parent_id=image_id, limit=200, sort="oldest")
        return {"ancestors": ancestors, "children": children}

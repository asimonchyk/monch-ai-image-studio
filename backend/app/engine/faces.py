"""Face detection, alignment and restoration (GFPGAN / CodeFormer).

Faces are found with OpenCV's YuNet detector (5 landmarks) when its model is
installed, otherwise with the Haar cascade bundled in OpenCV. Each face is
aligned to the FFHQ 512x512 template with a similarity transform, restored, and
pasted back through the inverse transform with a feathered mask.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch

log = logging.getLogger("studio.faces")

# FFHQ 512px template used by GFPGAN/CodeFormer (eyes, nose, mouth corners; image-left first)
FACE_TEMPLATE = np.array(
    [[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935], [201.26117, 371.41043], [313.08905, 371.15118]],
    dtype=np.float32,
)
FACE_SIZE = 512


def detect_faces(img_bgr: np.ndarray, yunet_path: Path | None, min_size: int = 24) -> list[np.ndarray]:
    """Return a 5x2 landmark array per face (image-left eye first)."""
    h, w = img_bgr.shape[:2]
    if yunet_path and yunet_path.is_file():
        # YuNet works best around 640px; detect on a resized copy for large images
        scale = min(1.0, 1280 / max(h, w))
        small = cv2.resize(img_bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else img_bgr
        det = cv2.FaceDetectorYN.create(str(yunet_path), "", (small.shape[1], small.shape[0]), 0.8, 0.3, 5000)
        _, faces = det.detect(small)
        out = []
        for f in faces if faces is not None else []:
            if f[2] / scale < min_size:
                continue
            pts = f[4:14].reshape(5, 2) / scale
            eyes = pts[:2][np.argsort(pts[:2, 0])]
            mouth = pts[3:5][np.argsort(pts[3:5, 0])]
            out.append(np.vstack([eyes, pts[2:3], mouth]).astype(np.float32))
        return out
    # Fallback: Haar cascade (no landmarks) - synthesise landmarks from the box
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    boxes = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_size, min_size))
    out = []
    for x, y, bw, bh in boxes if len(boxes) else []:
        # landmark positions relative to a Haar face box (empirical averages)
        rel = np.array([[0.31, 0.40], [0.69, 0.40], [0.50, 0.58], [0.35, 0.76], [0.65, 0.76]], np.float32)
        out.append(rel * np.array([bw, bh], np.float32) + np.array([x, y], np.float32))
    return out


_MASK: np.ndarray | None = None


def _face_mask() -> np.ndarray:
    """Soft elliptical mask covering forehead to chin in the FFHQ template."""
    global _MASK
    if _MASK is None:
        m = np.zeros((FACE_SIZE, FACE_SIZE), np.float32)
        cv2.ellipse(m, (256, 285), (165, 205), 0, 0, 360, 1.0, -1)
        _MASK = cv2.GaussianBlur(m, (0, 0), sigmaX=22)
    return _MASK


class FaceRestorer:
    def __init__(self, desc: Any, family: str):
        self.desc = desc  # spandrel descriptor
        self.family = family

    def _run(self, face_rgb: np.ndarray, device: str, half: bool, fidelity: float) -> np.ndarray:
        t = torch.from_numpy(face_rgb).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        t = t * 2 - 1  # these networks are trained on [-1, 1] input
        model = self.desc.model
        dtype = torch.float16 if half else torch.float32
        t = t.to(dtype)
        with torch.inference_mode():
            if self.family == "codeformer":
                out = model(t, weight=float(fidelity))[0]
            else:
                out = model(t)[0]
        out = ((out.float().clamp(-1, 1) + 1) / 2 * 255).round().byte()
        return out[0].permute(1, 2, 0).cpu().numpy()

    def restore(
        self,
        img_rgb: np.ndarray,
        *,
        yunet_path: Path | None,
        device: str,
        strength: float = 1.0,
        fidelity: float = 0.5,
        check: Callable[[], None] | None = None,
    ) -> tuple[np.ndarray, int]:
        bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        faces = detect_faces(bgr, yunet_path)
        if not faces:
            return img_rgb, 0
        half = device == "cuda" and self.desc.supports_half
        model = self.desc.model
        model.to(device)
        model.half() if half else model.float()
        result = img_rgb.astype(np.float32)
        h, w = img_rgb.shape[:2]
        for lm in faces:
            if check:
                check()
            M, _ = cv2.estimateAffinePartial2D(lm, FACE_TEMPLATE, method=cv2.LMEDS)
            if M is None:
                continue
            crop = cv2.warpAffine(img_rgb, M, (FACE_SIZE, FACE_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(135, 133, 132))
            try:
                restored = self._run(crop, device, half, fidelity)
            except Exception:  # noqa: BLE001 - one bad face must not fail the image
                log.exception("face restoration failed for one face")
                continue
            inv = cv2.invertAffineTransform(M)
            back = cv2.warpAffine(restored, inv, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
            # The networks repaint the whole 512px crop, background included, so only
            # a feathered ellipse around the face (in aligned-template space) is blended back.
            mask_back = cv2.warpAffine(_face_mask(), inv, (w, h), flags=cv2.INTER_LINEAR)
            a = (mask_back * float(strength))[..., None]
            result = result * (1 - a) + back.astype(np.float32) * a
        return np.clip(result + 0.5, 0, 255).astype(np.uint8), len(faces)

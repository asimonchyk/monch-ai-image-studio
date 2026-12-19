"""Image enhancement operations. Each is individually configurable.

Classical operations run on the CPU with OpenCV; "detail recovery" and "face
enhancement" use neural networks (an SR model and GFPGAN/CodeFormer) and are
executed by the service layer, which owns the model cache.
"""

from __future__ import annotations

import cv2
import numpy as np


def _blend(orig: np.ndarray, new: np.ndarray, strength: float) -> np.ndarray:
    s = float(np.clip(strength, 0, 1))
    if s >= 0.999:
        return new
    return cv2.addWeighted(new, s, orig, 1 - s, 0)


def denoise(img: np.ndarray, strength: float) -> np.ndarray:
    """Non-local means denoising. strength 0..1 maps to filter strength 3..15."""
    h = 3 + 12 * float(np.clip(strength, 0, 1))
    # NLM is O(pixels); on very large images denoise a downscaled luminance-safe version
    pixels = img.shape[0] * img.shape[1]
    if pixels > 16_000_000:
        return cv2.bilateralFilter(img, 9, 20 + 60 * strength, 9)
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)


def sharpen(img: np.ndarray, amount: float, radius: float = 1.2, threshold: int = 2) -> np.ndarray:
    """Unsharp mask."""
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=max(0.3, radius))
    diff = img.astype(np.int16) - blurred.astype(np.int16)
    mask = (np.abs(diff) >= threshold).astype(np.float32)
    out = img.astype(np.float32) + float(amount) * 1.5 * diff * mask
    return np.clip(out, 0, 255).astype(np.uint8)


def texture(img: np.ndarray, strength: float) -> np.ndarray:
    """Local-contrast "clarity": CLAHE on lightness plus a mid-frequency boost."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.0 + 2.0 * strength, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    sigma = max(2.0, min(img.shape[:2]) / 200)
    base = cv2.GaussianBlur(l2, (0, 0), sigmaX=sigma)
    detail = l2.astype(np.float32) - base.astype(np.float32)
    l3 = np.clip(l2.astype(np.float32) + detail * 0.6 * strength, 0, 255).astype(np.uint8)
    out = cv2.cvtColor(cv2.merge([l3, a, b]), cv2.COLOR_LAB2RGB)
    return _blend(img, out, min(1.0, 0.5 + strength / 2))


def color_correct(img: np.ndarray, strength: float) -> np.ndarray:
    """Gray-world white balance followed by a gentle per-channel levels stretch."""
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(0)
    gray = means.mean()
    wb = f * (gray / np.maximum(means, 1e-3))
    lo = np.percentile(wb.reshape(-1, 3), 0.5, axis=0)
    hi = np.percentile(wb.reshape(-1, 3), 99.5, axis=0)
    stretched = (wb - lo) / np.maximum(hi - lo, 1) * 255
    out = np.clip(stretched, 0, 255).astype(np.uint8)
    return _blend(img, out, strength)


def adjust(img: np.ndarray, contrast: float = 0.0, brightness: float = 0.0, saturation: float = 0.0, gamma: float = 1.0) -> np.ndarray:
    """Global adjustments. contrast/brightness/saturation in -1..1, gamma 0.2..3."""
    f = img.astype(np.float32) / 255.0
    if gamma != 1.0:
        f = np.power(np.clip(f, 0, 1), 1.0 / gamma)
    if brightness:
        f = f + brightness * 0.3
    if contrast:
        f = (f - 0.5) * (1 + contrast) + 0.5
    f = np.clip(f, 0, 1)
    if saturation:
        hsv = cv2.cvtColor((f * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * (1 + saturation), 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    return (f * 255 + 0.5).astype(np.uint8)


def auto_contrast(img: np.ndarray, strength: float) -> np.ndarray:
    """Stretch luminance between the 1st and 99th percentile (preserves hue)."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l = lab[..., 0].astype(np.float32)
    lo, hi = np.percentile(l, 1), np.percentile(l, 99)
    lab[..., 0] = np.clip((l - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
    return _blend(img, cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), strength)

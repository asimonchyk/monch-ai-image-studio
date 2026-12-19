"""Loading of super-resolution and face-restoration networks via spandrel.

spandrel recognises the architecture from the state dict (ESRGAN/RRDBNet as
used by Real-ESRGAN and 4x-UltraSharp, SRVGGNetCompact, SwinIR, GFPGAN,
CodeFormer, ...), so imported third-party models work without configuration.
Checkpoints are loaded with ``weights_only`` unpickling (no code execution).
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from ..jobs import UserFacingError

_extra_lock = threading.Lock()
_extra_installed = False


def _ensure_jit_script() -> None:
    """PyTorch 2.16 removed ``torch.jit.script``.

    spandrel_extra_arches 0.2 still decorates a plain helper with it when the
    CodeFormer architecture is imported. Running that helper eagerly gives the
    same result, so an identity decorator keeps the import working.
    """
    import torch

    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda obj=None, *args, **kwargs: obj  # type: ignore[attr-defined]


def _install_extra() -> None:
    global _extra_installed
    with _extra_lock:
        if _extra_installed:
            return
        _ensure_jit_script()
        try:
            import spandrel_extra_arches

            spandrel_extra_arches.install()  # adds CodeFormer and other non-MIT archs
        except ImportError:
            pass
        _extra_installed = True


def load_spandrel(path: Path, device: str = "cpu") -> Any:
    from spandrel import ImageModelDescriptor, ModelLoader

    _install_extra()
    try:
        desc = ModelLoader(device=device).load_from_file(str(path))
    except Exception as e:  # noqa: BLE001
        raise UserFacingError(f"Could not load '{path.name}': {e}") from e
    if not isinstance(desc, ImageModelDescriptor):
        raise UserFacingError(f"'{path.name}' is not an image-to-image model.")
    desc.eval()
    return desc


def describe(desc: Any) -> dict[str, Any]:
    return {
        "architecture": desc.architecture.name,
        "scale": desc.scale,
        "purpose": desc.purpose,
        "supports_half": desc.supports_half,
        "input_channels": desc.input_channels,
    }

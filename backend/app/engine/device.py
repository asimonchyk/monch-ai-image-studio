"""CUDA memory helpers and out-of-memory detection."""

from __future__ import annotations

import gc
import logging

import torch

log = logging.getLogger("studio.device")


def is_oom(e: BaseException) -> bool:
    if isinstance(e, torch.cuda.OutOfMemoryError):
        return True
    msg = str(e).lower()
    return "out of memory" in msg or "cudnn_status_alloc_failed" in msg or "cublas_status_alloc_failed" in msg


def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:  # noqa: BLE001
            pass


def dtype_for(precision: str, device: str) -> torch.dtype:
    if device == "cpu":
        return torch.float32
    return torch.float16 if precision == "fp16" else torch.float32


def vram_snapshot() -> dict[str, float]:
    if not torch.cuda.is_available():
        return {}
    free, total = torch.cuda.mem_get_info()
    return {
        "allocated_mb": torch.cuda.memory_allocated() / 2**20,
        "reserved_mb": torch.cuda.memory_reserved() / 2**20,
        "free_mb": free / 2**20,
        "total_mb": total / 2**20,
    }

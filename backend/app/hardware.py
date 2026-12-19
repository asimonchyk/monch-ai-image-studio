"""GPU detection, monitoring (nvidia-smi) and hardware-aware defaults."""

from __future__ import annotations

import logging
import os
import platform
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any

log = logging.getLogger("studio.hardware")

GB = 1024**3


@dataclass
class GpuStatus:
    available: bool
    index: int = 0
    name: str | None = None
    driver_version: str | None = None
    memory_total_mb: int | None = None
    memory_used_mb: int | None = None
    memory_free_mb: int | None = None
    utilization_pct: int | None = None
    temperature_c: int | None = None
    power_draw_w: float | None = None
    source: str = "none"  # nvidia-smi | torch | none


_SMI_FIELDS = "index,name,driver_version,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw"
_cache: dict[str, Any] = {"t": 0.0, "v": None}
_cache_lock = threading.Lock()


def _num(v: str) -> float | None:
    v = v.strip()
    try:
        return float(v)
    except ValueError:
        return None  # "[N/A]" etc.


def query_nvidia_smi() -> list[GpuStatus]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run(
            [exe, f"--query-gpu={_SMI_FIELDS}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError) as e:
        log.debug("nvidia-smi failed: %s", e)
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 9:
            continue
        idx, name, drv, tot, used, free, util, temp, power = parts[:9]
        gpus.append(
            GpuStatus(
                available=True,
                index=int(_num(idx) or 0),
                name=name,
                driver_version=drv,
                memory_total_mb=int(_num(tot) or 0),
                memory_used_mb=int(_num(used) or 0),
                memory_free_mb=int(_num(free) or 0),
                utilization_pct=None if _num(util) is None else int(_num(util)),  # type: ignore[arg-type]
                temperature_c=None if _num(temp) is None else int(_num(temp)),  # type: ignore[arg-type]
                power_draw_w=_num(power),
                source="nvidia-smi",
            )
        )
    return gpus


def gpu_status(max_age: float = 1.0) -> GpuStatus:
    """Current status of the primary GPU (cached for ``max_age`` seconds)."""
    with _cache_lock:
        if _cache["v"] is not None and time.time() - _cache["t"] < max_age:
            return _cache["v"]
    gpus = query_nvidia_smi()
    st = gpus[0] if gpus else _torch_status()
    with _cache_lock:
        _cache.update(t=time.time(), v=st)
    return st


def _torch_status() -> GpuStatus:
    try:
        import torch

        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            return GpuStatus(
                available=True,
                name=torch.cuda.get_device_name(0),
                memory_total_mb=total // 2**20,
                memory_free_mb=free // 2**20,
                memory_used_mb=(total - free) // 2**20,
                source="torch",
            )
    except Exception:  # noqa: BLE001
        pass
    return GpuStatus(available=False)


# ---------------------------------------------------------------------------
# Torch / CUDA compatibility
# ---------------------------------------------------------------------------


def torch_info() -> dict[str, Any]:
    info: dict[str, Any] = {"installed": False}
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        info["error"] = f"PyTorch is not importable: {e}"
        return info
    info.update(
        installed=True,
        version=torch.__version__,
        cuda_build=torch.version.cuda,
        cuda_available=torch.cuda.is_available(),
        mps_available=bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
    )
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        arch = f"sm_{major}{minor}"
        arch_list = torch.cuda.get_arch_list()
        # A cubin for sm_XY runs on any GPU with the same major version and minor >= Y
        # (e.g. the sm_60 build runs on a GTX 1060, which is sm_61); PTX (compute_XY)
        # can be JIT-compiled for any newer GPU.
        def _ok(a: str) -> bool:
            kind, _, num = a.partition("_")
            if not num.isdigit():
                return False
            n = int(num)
            if kind == "sm":
                return n // 10 == major and n % 10 <= minor
            return kind == "compute" and n <= major * 10 + minor

        supported = any(_ok(a) for a in arch_list)
        info.update(
            device_name=torch.cuda.get_device_name(0),
            compute_capability=f"{major}.{minor}",
            arch=arch,
            arch_list=arch_list,
            arch_supported=supported,
            bf16_supported=torch.cuda.is_bf16_supported(),
        )
    return info


def compatibility_report() -> dict[str, Any]:
    """Human-readable checks shown on the dashboard and by scripts/check_gpu.py."""
    checks: list[dict[str, str]] = []
    st = gpu_status(max_age=0)
    ti = torch_info()

    def add(level: str, title: str, detail: str) -> None:
        checks.append({"level": level, "title": title, "detail": detail})

    if st.available:
        add("ok", "NVIDIA GPU detected", f"{st.name}, {st.memory_total_mb} MB VRAM, driver {st.driver_version or 'unknown'}")
    else:
        add("warn", "No NVIDIA GPU detected", "Everything works on the CPU, but generation will be very slow.")

    if not ti.get("installed"):
        add("error", "PyTorch missing", ti.get("error", "Install the backend requirements."))
    elif st.available and not ti.get("cuda_available"):
        add(
            "error",
            "PyTorch cannot use the GPU",
            f"Installed torch {ti.get('version')} has no working CUDA support (build: {ti.get('cuda_build')}). "
            "Reinstall it from the CUDA wheel index (see README).",
        )
    elif ti.get("cuda_available"):
        if ti.get("arch_supported"):
            add("ok", "PyTorch CUDA build matches the GPU", f"torch {ti['version']}, {ti['arch']} supported")
        else:
            add(
                "error",
                "PyTorch build does not support this GPU",
                f"{ti['device_name']} is {ti['arch']}, but this torch build targets {', '.join(ti['arch_list'])}. "
                "GTX 10xx (Pascal) cards need the cu126 wheels; GTX 16xx / RTX 20xx and newer can use cu132.",
            )

    if st.available and st.memory_total_mb:
        vram = st.memory_total_mb / 1024
        if vram < 4:
            add("warn", "Low VRAM", "Under 4 GB: sequential CPU offload will be used; expect slow generation.")
        elif vram < 8:
            add("ok", "6 GB class GPU", "SD 1.5 runs fully on the GPU in FP16; SDXL needs CPU offload.")
        if st.temperature_c is not None and st.temperature_c >= 85:
            add(
                "warn",
                f"GPU is running hot ({st.temperature_c}°C)",
                "Above roughly 83°C the card lowers its clock speed and everything slows down. Check fans and airflow, "
                "or set a thermal pause limit in Settings.",
            )
        if st.name and "GTX 16" in st.name:
            add("warn", "GTX 16xx FP16 issue", "These cards produce black images in FP16; FP32 is used automatically.")
    return {"checks": checks, "gpu": asdict(st), "torch": ti, "platform": platform.platform(), "python": platform.python_version()}


# ---------------------------------------------------------------------------
# Hardware profile -> inference defaults
# ---------------------------------------------------------------------------


@dataclass
class HardwareProfile:
    device: str  # cuda | cpu
    tier: str  # cpu | low | medium | high | ultra
    vram_gb: float
    precision: str  # fp16 | fp32
    offload: str  # none | model | sequential
    attention_slicing: bool
    vae_tiling: bool
    max_recommended_px: int  # long edge for SD1.5 generation without offload
    upscale_tile: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_profile(prefs: Any | None = None) -> HardwareProfile:
    """Pick safe inference settings from the detected hardware and user prefs."""
    want = getattr(prefs, "device", "auto") if prefs else "auto"
    ti = torch_info()
    cuda_ok = bool(ti.get("cuda_available")) and ti.get("arch_supported", True)
    if want == "cpu" or not cuda_ok or os.environ.get("STUDIO_FORCE_CPU") == "1":
        prof = HardwareProfile("cpu", "cpu", 0.0, "fp32", "none", False, True, 512, 256)
    else:
        st = gpu_status()
        vram = (st.memory_total_mb or 0) / 1024
        name = st.name or ti.get("device_name") or ""
        # GTX 16xx (Turing without tensor cores) produce NaN/black images in FP16.
        fp16_ok = "GTX 16" not in name
        precision = "fp16" if fp16_ok else "fp32"
        if vram < 3.5:
            prof = HardwareProfile("cuda", "low", vram, precision, "sequential", True, True, 512, 128)
        elif vram < 5:
            prof = HardwareProfile("cuda", "low", vram, precision, "model", True, True, 512, 192)
        elif vram < 7.5:
            prof = HardwareProfile("cuda", "medium", vram, precision, "none", True, True, 768, 256)
        elif vram < 12:
            prof = HardwareProfile("cuda", "high", vram, precision, "none", False, True, 1024, 384)
        else:
            prof = HardwareProfile("cuda", "ultra", vram, precision, "none", False, False, 1536, 512)
        if precision == "fp32" and prof.offload == "none" and vram < 7.5:
            prof.offload = "model"

    if prefs is not None:
        if prefs.precision != "auto" and prof.device == "cuda":
            prof.precision = prefs.precision
        if prefs.offload != "auto" and prof.device == "cuda":
            prof.offload = prefs.offload
        if prefs.attention_slicing != "auto":
            prof.attention_slicing = prefs.attention_slicing == "on"
        prof.vae_tiling = bool(prefs.vae_tiling)
    return prof


def free_vram_bytes() -> int | None:
    try:
        import torch

        if torch.cuda.is_available():
            free, _ = torch.cuda.mem_get_info()
            # memory torch has cached but not in use is also available to us
            return int(free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated())
    except Exception:  # noqa: BLE001
        pass
    return None


def system_memory() -> dict[str, int | None]:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        avail = os.sysconf("SC_AVPHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
        total, free = pages * size, avail * size
    except (ValueError, OSError, AttributeError):
        total = free = None
    # MemAvailable is the honest number on Linux (includes reclaimable cache)
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    free = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass
    return {"total_bytes": total, "available_bytes": free}


def thermal_wait(limit_c: int, report, check, max_wait_s: float = 600) -> None:
    """Block while the GPU is at/above ``limit_c`` until it cools 5 degrees below it."""
    if not limit_c:
        return
    st = gpu_status(max_age=2.0)
    if st.temperature_c is None or st.temperature_c < limit_c:
        return
    t0 = time.time()
    while time.time() - t0 < max_wait_s:
        check()
        st = gpu_status(max_age=0)
        if st.temperature_c is None or st.temperature_c <= limit_c - 5:
            return
        report(f"GPU at {st.temperature_c}°C - pausing to cool below {limit_c - 5}°C")
        time.sleep(2)

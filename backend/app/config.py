"""Application configuration.

Static settings come from (highest priority first): environment variables
prefixed ``STUDIO_``, then a YAML file (``STUDIO_CONFIG`` or ``./config.yaml``),
then the defaults below. User-adjustable preferences that the Settings screen
can change at runtime live in ``<data_dir>/preferences.json`` (see ``prefs``).
"""

from __future__ import annotations

import ipaddress
import json
import os
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

# Privacy: make sure no library phones home. These are set before any
# Hugging Face / diffusers import happens (app/__init__.py imports this module).
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
# Models are loaded from local folders only; the hub is contacted solely by the
# explicit, user-approved download endpoint (which lifts this per call).
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _yaml_path() -> Path:
    return Path(os.environ.get("STUDIO_CONFIG", "config.yaml"))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="STUDIO_", extra="ignore")

    host: str = "127.0.0.1"
    port: int = 7860
    # Binding to a non-loopback address is refused unless this is true.
    allow_remote: bool = False
    data_dir: Path = Path("data")
    # Extra folders the model importer may read files from (besides data/models/inbox).
    import_dirs: list[Path] = Field(default_factory=list)
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://127.0.0.1:5173", "http://localhost:5173"]
    )
    max_upload_mb: int = 64
    max_model_upload_gb: int = 16
    # Largest input image accepted (pixels) and largest output produced.
    max_input_pixels: int = 40_000_000
    max_output_pixels: int = 7680 * 7680
    frontend_dist: Path | None = None
    log_level: str = "info"

    @field_validator("host")
    @classmethod
    def _check_host(cls, v: str) -> str:
        return v.strip()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        sources: list[PydanticBaseSettingsSource] = [init_settings, env_settings]
        if _yaml_path().is_file():
            sources.append(YamlConfigSettingsSource(settings_cls, yaml_file=_yaml_path()))
        return tuple(sources)

    # ---- derived paths -------------------------------------------------
    @property
    def root(self) -> Path:
        return self.data_dir.resolve()

    @property
    def uploads_dir(self) -> Path:
        return self.root / "uploads"

    @property
    def images_dir(self) -> Path:
        return self.root / "images"

    @property
    def thumbs_dir(self) -> Path:
        return self.root / "thumbs"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def inbox_dir(self) -> Path:
        return self.models_dir / "inbox"

    @property
    def tmp_dir(self) -> Path:
        return self.root / "tmp"

    @property
    def db_path(self) -> Path:
        return self.root / "studio.db"

    def ensure_dirs(self) -> None:
        for d in (
            self.uploads_dir,
            self.images_dir,
            self.thumbs_dir,
            self.inbox_dir,
            self.tmp_dir,
            self.models_dir / "diffusion",
            self.models_dir / "upscalers",
            self.models_dir / "face",
        ):
            d.mkdir(parents=True, exist_ok=True)

    def is_loopback(self) -> bool:
        if self.host in ("localhost",):
            return True
        try:
            return ipaddress.ip_address(self.host).is_loopback
        except ValueError:
            return False


@lru_cache
def get_settings() -> Settings:
    return Settings()


# ---------------------------------------------------------------------------
# Runtime preferences (editable from the UI)
# ---------------------------------------------------------------------------


class Preferences(BaseModel):
    device: Literal["auto", "cuda", "cpu"] = "auto"
    precision: Literal["auto", "fp16", "fp32"] = "auto"
    # auto = chosen from detected VRAM; none = whole model on GPU;
    # model = model CPU offload; sequential = sequential CPU offload (lowest VRAM).
    offload: Literal["auto", "none", "model", "sequential"] = "auto"
    attention_slicing: Literal["auto", "on", "off"] = "auto"
    vae_tiling: bool = True
    tile_size: int = Field(0, ge=0, le=2048)  # 0 = automatic from free VRAM
    tile_overlap: int = Field(32, ge=0, le=256)
    cpu_fallback: bool = True
    default_diffusion_model: str | None = None
    default_upscaler: str | None = None
    default_face_model: str | None = None
    keep_models_loaded: bool = True
    embed_metadata: bool = True
    # Pause jobs between steps/tiles while the GPU is at or above this temperature (0 = off).
    thermal_limit_c: int = Field(0, ge=0, le=100)


class PreferencesStore:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._prefs = self._load()

    def _load(self) -> Preferences:
        if self.path.is_file():
            try:
                return Preferences.model_validate(json.loads(self.path.read_text()))
            except Exception:  # corrupt file: fall back to defaults, keep a copy
                self.path.rename(self.path.with_suffix(".json.bak"))
        return Preferences()

    def get(self) -> Preferences:
        with self._lock:
            return self._prefs.model_copy()

    def update(self, patch: dict[str, Any]) -> Preferences:
        with self._lock:
            merged = {**self._prefs.model_dump(), **patch}
            self._prefs = Preferences.model_validate(merged)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(self._prefs.model_dump_json(indent=2))
            tmp.replace(self.path)
            return self._prefs.model_copy()

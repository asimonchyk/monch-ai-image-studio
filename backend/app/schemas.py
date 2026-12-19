"""Request bodies for the REST API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from .engine.diffusion import SCHEDULERS

Sampler = Literal[tuple(SCHEDULERS.keys())]  # type: ignore[valid-type]


class _Diffusion(BaseModel):
    prompt: str = Field("", max_length=4000)
    negative_prompt: str = Field("", max_length=4000)
    model_id: str | None = None
    steps: int = Field(25, ge=1, le=150)
    cfg_scale: float = Field(7.0, ge=1.0, le=30.0)
    seed: int = Field(-1, ge=-1, le=2**32 - 1)
    batch_count: int = Field(1, ge=1, le=16, description="Images generated one after another (batch size is always 1)")
    sampler: Sampler = "dpmpp_2m_karras"  # type: ignore[valid-type]


class GenerateRequest(_Diffusion):
    prompt: str = Field(..., min_length=1, max_length=4000)
    width: int = Field(512, ge=256, le=2048)
    height: int = Field(512, ge=256, le=2048)

    @field_validator("width", "height")
    @classmethod
    def _mult8(cls, v: int) -> int:
        if v % 8:
            raise ValueError("must be a multiple of 8")
        return v


class Outpaint(BaseModel):
    left: int = Field(0, ge=0, le=1024)
    right: int = Field(0, ge=0, le=1024)
    top: int = Field(0, ge=0, le=1024)
    bottom: int = Field(0, ge=0, le=1024)


class Img2ImgRequest(_Diffusion):
    image_id: str = Field(..., min_length=1, max_length=64)
    mode: Literal["img2img", "variation", "inpaint", "outpaint"] = "img2img"
    strength: float = Field(0.6, ge=0.01, le=1.0)
    max_side: int | None = Field(None, ge=256, le=2048, description="Working resolution (long edge)")
    mask_image: str | None = Field(None, max_length=60_000_000, description="PNG data URL; white = repaint")
    mask_blur: int = Field(8, ge=0, le=64)
    inpaint_area: Literal["whole", "masked"] = "whole"
    mask_padding: int = Field(32, ge=0, le=256)
    outpaint: Outpaint | None = None


class Op(BaseModel):
    enabled: bool = False
    strength: float = Field(0.5, ge=0.0, le=1.0)


class DetailOp(Op):
    model_id: str | None = None


class FaceOp(Op):
    strength: float = Field(0.8, ge=0.0, le=1.0)
    fidelity: float = Field(0.5, ge=0.0, le=1.0, description="CodeFormer only: 0 = quality, 1 = faithful")
    model_id: str | None = None


class AdjustOp(BaseModel):
    enabled: bool = False
    auto: bool = False
    contrast: float = Field(0.0, ge=-1.0, le=1.0)
    brightness: float = Field(0.0, ge=-1.0, le=1.0)
    saturation: float = Field(0.0, ge=-1.0, le=1.0)
    gamma: float = Field(1.0, ge=0.2, le=3.0)


class SharpenOp(BaseModel):
    enabled: bool = False
    amount: float = Field(0.5, ge=0.0, le=2.0)
    radius: float = Field(1.2, ge=0.3, le=5.0)


class EnhanceOps(BaseModel):
    denoise: Op = Op()
    detail: DetailOp = DetailOp()
    face: FaceOp = FaceOp()
    color: Op = Op()
    contrast: AdjustOp = AdjustOp()
    texture: Op = Op()
    sharpen: SharpenOp = SharpenOp()

    def any_enabled(self) -> bool:
        return any(getattr(self, k).enabled for k in type(self).model_fields)


class UpscaleRequest(BaseModel):
    image_id: str = Field(..., min_length=1, max_length=64)
    model_id: str | None = None
    mode: Literal["factor", "resolution"] = "factor"
    factor: float = Field(4.0, gt=1.0, le=16.0)
    target: Literal["2k", "4k", "8k"] = "4k"
    tile_size: int = Field(0, ge=0, le=2048, description="0 = automatic from free VRAM")
    tile_overlap: int | None = Field(None, ge=0, le=256)
    device: Literal["auto", "cuda", "cpu"] = "auto"
    enhance: EnhanceOps | None = None


class EnhanceRequest(BaseModel):
    image_id: str = Field(..., min_length=1, max_length=64)
    operations: EnhanceOps
    device: Literal["auto", "cuda", "cpu"] = "auto"


class DownloadRequest(BaseModel):
    confirm: bool = Field(False, description="Must be true: the user approved downloading this model")
    allow_incompatible: bool = False


class ImportPathRequest(BaseModel):
    path: str
    kind: Literal["diffusion", "upscaler", "face"]
    name: str | None = Field(None, max_length=100)
    move: bool = False


class DefaultModelRequest(BaseModel):
    model_id: str | None


class ImagePatch(BaseModel):
    favorite: bool | None = None


class ExportRequest(BaseModel):
    ids: list[str] = Field(..., min_length=1, max_length=1000)
    include_metadata: bool = True

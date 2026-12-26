"""Estimate + decode-preview routes (split from server.py)."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import click
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from pydantic import BaseModel, Field

from tileupscale.api import deps as D
from tileupscale.api.uploads import header_name, save_upload
from tileupscale.config import UpscaleConfig
from tileupscale.planning import preflight, time_estimate
from tileupscale.schema import CropRect, FilterSettings

router = APIRouter()


class EstimateBody(BaseModel):
    src_w: int = Field(gt=0)
    src_h: int = Field(gt=0)
    scale: float = Field(gt=0)
    model: str = "RealESRGAN_x4plus"
    device: str = "auto"
    model_ready: bool | None = None
    filters: FilterSettings | None = None
    measured_mp_s: float | None = None
    tile: int | None = None
    half: bool | None = None
    algorithm: str | None = None
    draft: bool = False


@router.post("/api/estimate")
def api_estimate(body: EstimateBody) -> dict[str, Any]:
    """Honest time range; prefers learned MP/s from past jobs on this machine."""
    return time_estimate(**dict(body))


class PreflightBody(BaseModel):
    src_w: int = Field(gt=0)
    src_h: int = Field(gt=0)
    scale: float | None = None
    target_size: int | None = None
    width: int | None = None
    height: int | None = None
    model: str = "RealESRGAN_x4plus"
    device: str = "auto"
    half: bool | None = None
    tile: int | None = None
    algorithm: str | None = None
    crop: CropRect | None = None
    format: str = "auto"
    bit_depth: int | str = 8
    fast: bool = False
    draft: bool = False


@router.post("/api/preflight")
def api_preflight(body: PreflightBody) -> dict[str, Any]:
    """Structured sizing + resource check before enqueueing a job."""
    options = dict(body)
    src_w, src_h = options.pop("src_w"), options.pop("src_h")
    options["tile"] = options["tile"] or "auto"
    options["crop"] = body.crop.as_tuple() if body.crop else None
    try:
        return preflight(
            UpscaleConfig(**options), src_w, src_h, disk_path=D.JOBS_ROOT, keeps_pass_files=True
        )
    except click.UsageError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/api/decode-preview")
async def decode_preview(file: UploadFile = File(...)) -> Response:
    """Decode any supported input format to a browser-safe PNG preview."""
    with tempfile.TemporaryDirectory(prefix="upscale-decode-") as td:
        src = await save_upload(file, Path(td))
        try:
            headers, data = await run_in_threadpool(_preview_png, src)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(400, f"Could not decode image: {exc}") from exc
    headers["X-Source-Name"] = header_name(file.filename)
    return Response(content=data, media_type="image/png", headers=headers)


def _preview_png(src: Path) -> tuple[dict[str, str], bytes]:
    from tileupscale.io_utils import load_rgba, write_preview_array

    rgb, alpha, _mode = load_rgba(src)
    out = write_preview_array(rgb, alpha, src.with_name("decoded.png"), max_edge=4096)
    headers = {
        "X-Image-Width": str(rgb.shape[1]),
        "X-Image-Height": str(rgb.shape[0]),
        "X-Has-Alpha": "1" if alpha is not None else "0",
        "Cache-Control": "no-store",
    }
    return headers, out.read_bytes()

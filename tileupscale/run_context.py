"""Shared execute prelude for Torch / ONNX paths (C-001 Step 5)."""

from __future__ import annotations

import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .config import UpscaleConfig
from .geometry import clamp_overlap, planned_passes, scaled_size
from .job_prep import PreparedJob


def input_fingerprint(cfg: UpscaleConfig) -> str:
    try:
        ip = Path(cfg.input) if cfg.input is not None else None
        if ip is not None and ip.is_file():
            st = ip.stat()
            return f"{ip.name}:{st.st_size}:{int(st.st_mtime)}"
    except OSError:
        pass
    return ""


def input_key(cfg: UpscaleConfig, prep: PreparedJob) -> str:
    """Input file plus a checksum of sampled rows, so a changed crop or filter restarts."""
    step = max(1, prep.img.shape[0] // 64)
    return f"{input_fingerprint(cfg)}:{zlib.crc32(np.ascontiguousarray(prep.img[::step])):08x}"


def model_key(cfg: UpscaleConfig, name: str) -> str:
    """Model plus everything that changes its weights."""
    blend = f"{cfg.blend_model}@{cfg.blend}" if cfg.blend_model else ""
    return f"{name}|{cfg.denoise}|{blend}"


def _blank_mask(prep: PreparedJob) -> np.ndarray | None:
    """Fully transparent pixels, or None when there are none worth skipping."""
    if prep.alpha is None or prep.original_mode not in ("RGBA", "LA"):
        return None
    plane = prep.alpha[:, :, 0] if prep.alpha.ndim == 3 else prep.alpha
    blank = np.asarray(plane == 0)
    return blank if blank.any() else None


def run_canvas_targets(prep: PreparedJob) -> tuple[int, int]:
    """Padded-canvas target size for ``pipeline.run`` (seamless unwrap later)."""
    return scaled_size(prep.img.shape[1], prep.img.shape[0], prep.scale)


def build_run_kwargs(
    *,
    prep: PreparedJob,
    cfg: UpscaleConfig,
    tile: int,
    overlap: int,
    model_scale: int,
    model_key: str,
    device: Any,
    fp16: bool,
    descriptor: Any = None,
    infer_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    progress_callback: Callable[[str, float], None] | None = None,
    on_progress: Callable[[dict], None] | None = None,
) -> dict[str, Any]:
    """Common ``pipeline.run(...)`` kwargs shared by Torch and ONNX execute paths."""
    overlap = clamp_overlap(overlap, tile)
    run_tw, run_th = run_canvas_targets(prep)
    return {
        "img": prep.img,
        "scale": prep.scale,
        "descriptor": descriptor,
        "device": device,
        "fp16": fp16,
        "tile": tile,
        "overlap": overlap,
        "show_progress": prep.show,
        "model_scale": model_scale,
        "disk_intermediate_threshold": cfg.disk_intermediate_threshold,
        "progress_callback": progress_callback,
        "cancel_event": cfg.cancel_event,
        "pause_event": cfg.pause_event,
        "strength": 1.0,  # strength applied in finalize against unpadded source
        "job_dir": cfg.job_dir,
        "resume_from_checkpoint": cfg.resume_from_checkpoint,
        "mid_pass_previews": cfg.mid_pass_previews and cfg.job_dir is not None,
        "on_progress": on_progress,
        "target_w": run_tw,
        "target_h": run_th,
        "infer_fn": infer_fn,
        "model_key": model_key,
        "input_key": input_key(cfg, prep),
        "batch_size": int(cfg.batch_size or 1),
        "draft": cfg.draft,
        "blank": _blank_mask(prep),
    }


def log_pass_summary(
    prep: PreparedJob,
    *,
    device_label: str,
    model_name: str,
    model_scale: int,
    tile: int | None = None,
) -> int:
    """Log device/model/passes line; return pass count."""
    passes = planned_passes(prep.scale, model_scale, draft=prep.cfg.draft)
    if prep.show:
        extra = f"  |  Tile: {tile}" if tile is not None else ""
        prep.log(
            f"{device_label}  |  Model: {model_name}  |  "
            f"Scale: {prep.scale:.3f}x  |  Passes: {passes}  |  "
            f"Model scale: {model_scale}x{extra}"
        )
    return passes

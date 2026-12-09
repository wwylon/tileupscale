"""Shared execute prelude for Torch / ONNX paths (C-001 Step 5)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .config import UpscaleConfig
from .geometry import clamp_overlap, compute_passes, scaled_size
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
        "resume_from_checkpoint": bool(getattr(cfg, "resume_from_checkpoint", False)),
        "mid_pass_previews": cfg.mid_pass_previews and cfg.job_dir is not None,
        "on_progress": on_progress,
        "target_w": run_tw,
        "target_h": run_th,
        "infer_fn": infer_fn,
        "model_key": model_key,
        "input_key": input_fingerprint(cfg),
        "batch_size": int(getattr(cfg, "batch_size", 1) or 1),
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
    passes = compute_passes(prep.scale, model_scale)
    if prep.show:
        extra = f"  |  Tile: {tile}" if tile is not None else ""
        prep.log(
            f"{device_label}  |  Model: {model_name}  |  "
            f"Scale: {prep.scale:.3f}x  |  Passes: {passes}  |  "
            f"Model scale: {model_scale}x{extra}"
        )
    return passes

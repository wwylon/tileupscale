"""Pure geometry helpers: scale/targets, passes, overlap, seamless unwrap margins."""

from __future__ import annotations

import math
from typing import Any

import click

# Soft cap on output pixels for a single job (≈ 200 megapixels).
MAX_OUTPUT_PIXELS = 200_000_000


def resolve_model_scale(descriptor: Any, fallback: int = 4) -> int:
    """Read scale from spandrel descriptor, else fallback."""
    scale = getattr(descriptor, "scale", None)
    if scale is None:
        return fallback
    try:
        return int(scale)
    except (TypeError, ValueError):
        return fallback


def parse_crop(text: str) -> tuple[int, int, int, int]:
    """``"x,y,w,h"`` → ints; raises ValueError with a readable message."""
    parts = [p.strip() for p in str(text).split(",")]
    if len(parts) != 4 or not all(p.lstrip("-").isdigit() for p in parts):
        raise ValueError("crop must be x,y,w,h (whole numbers)")
    x, y, w, h = (int(p) for p in parts)
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        raise ValueError("crop needs non-negative x,y and positive w,h")
    return x, y, w, h


def compute_passes(scale: float, model_scale: int = 4) -> int:
    if scale <= 1.0:
        return 0
    ms = max(2, int(model_scale))
    floor_passes = max(1, int(math.log(scale, ms)))
    intermediate = ms**floor_passes
    remaining = scale / intermediate
    if remaining <= 1.5:
        return floor_passes
    return floor_passes + 1


def planned_passes(scale: float, model_scale: int = 4, *, draft: bool = False) -> int:
    """Passes a job will run. Draft mode stops after one and resizes the rest."""
    passes = compute_passes(scale, model_scale)
    return min(passes, 1) if draft else passes


def clamp_overlap(overlap: int, tile: int) -> int:
    overlap = max(0, int(overlap))
    if overlap >= tile // 2:
        return max(0, tile // 4)
    return overlap


def scaled_size(width: int, height: int, scale: float) -> tuple[int, int]:
    """Rounded (w, h) after multiplying by scale."""
    return round(width * scale), round(height * scale)


def output_dimensions(
    src_w: int,
    src_h: int,
    *,
    scale: float | None = None,
    target_size: int | None = None,
    width: int | None = None,
    height: int | None = None,
    enforce_budget: bool = False,
) -> tuple[int, int, float]:
    """Return (out_w, out_h, effective_scale).

    When ``enforce_budget`` is True, raise ``click.UsageError`` if the pixel
    budget is exceeded (execution / create-job path). Estimates leave it False.
    """
    if width is not None and height is not None:
        eff = max(width / src_w, height / src_h)
        tw, th = int(width), int(height)
    elif target_size is not None:
        long_edge = max(src_w, src_h)
        eff = target_size / long_edge
        tw, th = round(src_w * eff), round(src_h * eff)
    elif scale is not None:
        eff = float(scale)
        tw, th = round(src_w * eff), round(src_h * eff)
    else:
        raise ValueError("Need scale, target_size, or width×height")
    if eff <= 0:
        raise click.UsageError("Scale must be positive.")
    if tw <= 0 or th <= 0:
        raise click.UsageError("Output dimensions must be positive.")
    if enforce_budget and tw * th > MAX_OUTPUT_PIXELS:
        raise click.UsageError(
            f"Output {tw}×{th} exceeds the {MAX_OUTPUT_PIXELS:,} pixel budget."
        )
    return tw, th, float(eff)


def resolve_scale_and_targets(
    cfg: Any, content_w: int, content_h: int
) -> tuple[float, int, int]:
    """Return (scale_for_sr, exact_target_w, exact_target_h) from an UpscaleConfig-like."""
    tw, th, scale = output_dimensions(
        content_w,
        content_h,
        scale=getattr(cfg, "scale", None),
        target_size=getattr(cfg, "target_size", None),
        width=getattr(cfg, "width", None),
        height=getattr(cfg, "height", None),
        enforce_budget=True,
    )
    return scale, tw, th


def validate_sizing(cfg: Any) -> None:
    if getattr(cfg, "scale", None) is not None and getattr(cfg, "target_size", None) is not None:
        raise click.UsageError("Specify --scale or --target-size, not both.")
    has_scale = getattr(cfg, "scale", None) is not None
    has_target = getattr(cfg, "target_size", None) is not None
    width = getattr(cfg, "width", None)
    height = getattr(cfg, "height", None)
    has_wh = width is not None and height is not None
    if (width is None) ^ (height is None):
        raise click.UsageError("Specify both width and height, or neither.")
    if not (has_scale or has_target or has_wh):
        raise click.UsageError("Specify --scale, --target-size, or width×height.")


def seamless_unwrap_margins(
    result_shape_or_arr: Any, content_w: int, content_h: int, pad: int
) -> tuple[int, int]:
    """Output-space pad margins (pad_y, pad_x) for non-integer scales too."""
    if pad <= 0:
        return 0, 0
    if hasattr(result_shape_or_arr, "shape"):
        out_h, out_w = result_shape_or_arr.shape[:2]
    else:
        out_h, out_w = int(result_shape_or_arr[0]), int(result_shape_or_arr[1])
    padded_w = content_w + 2 * pad
    padded_h = content_h + 2 * pad
    py = int(round(pad * out_h / max(padded_h, 1)))
    px = int(round(pad * out_w / max(padded_w, 1)))
    return max(0, py), max(0, px)


def seamless_unwrap_scale(
    result: Any, content_w: int, content_h: int, pad: int
) -> int:
    """Backward-compatible integer factor (max of axis ratios, rounded).

    Prefer :func:`seamless_unwrap_margins` for correct non-integer crops.
    """
    py, px = seamless_unwrap_margins(result, content_w, content_h, pad)
    if pad <= 0:
        return 1
    return max(1, int(round(max(py, px) / max(pad, 1))))

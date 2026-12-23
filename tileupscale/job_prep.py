"""Shared prepare / finalize for classical, Torch, and ONNX execution paths."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import click
import numpy as np

from .config import UpscaleConfig
from .filters import (
    any_post_filters,
    any_pre_filters,
    apply_post_filters,
    apply_pre_filters,
    unwrap_seamless,
    wrap_seamless,
)
from .geometry import (
    MAX_OUTPUT_PIXELS,
    clamp_overlap,
    resolve_scale_and_targets,
    scaled_size,
    seamless_unwrap_margins,
    seamless_unwrap_scale,
    validate_sizing,
)
from .io_utils import (
    check_output_format,
    lanczos_resize,
    load_rgba_with_meta,
    output_extension,
    probe_image_size,
    resolve_output_bit_depth,
    save_image,
    write_preview_array,
)
from .naming import OutputExists, resolve_output_path
from .rows import bands, lanczos_rows
from .schema import FilterSettings, OnExists

if TYPE_CHECKING:
    from .io_utils import ImageMeta

# Re-exports for callers that imported geometry helpers from job_prep.
__all__ = [
    "MAX_OUTPUT_PIXELS",
    "PreparedJob",
    "apply_strength",
    "clamp_overlap",
    "finalize_result",
    "prepare_job",
    "resolve_scale_and_targets",
    "scaled_size",
    "seamless_unwrap_margins",
    "seamless_unwrap_scale",
    "validate_sizing",
]


@dataclass
class PreparedJob:
    cfg: UpscaleConfig
    img: np.ndarray
    """Image after crop + pre-filters (+ optional seamless pad)."""
    alpha: np.ndarray | None
    original_mode: str
    image_meta: ImageMeta | None
    content_w: int
    content_h: int
    """Unpadded content size (for targets and unwrap)."""
    unpadded: np.ndarray
    """Pre-filter image before seamless pad (for strength blend)."""
    scale: float
    """Cover/scale factor used for SR."""
    target_w: int
    target_h: int
    """Exact output dimensions (W×H exact when both set)."""
    pad: int
    filters: FilterSettings
    show: bool
    log: Callable[[str], None]
    out_path: Path
    """File the result will be written to, decided before any work starts."""


def crop_box(cfg: UpscaleConfig, w: int, h: int) -> tuple[int, int, int, int]:
    """``cfg.crop`` clamped to the image as (x0, y0, x1, y1); whole image without a crop."""
    if cfg.crop is None:
        return 0, 0, w, h
    x, y, cw, ch = (int(v) for v in cfg.crop)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x0 + max(0, cw)), min(h, y0 + max(0, ch))
    if x1 <= x0 or y1 <= y0:
        raise click.UsageError("Crop rectangle is empty or outside the image.")
    return x0, y0, x1, y1


def plan_output(
    cfg: UpscaleConfig,
    size: tuple[int, int] | None = None,
    *,
    source_bits: int | None = None,
) -> Path:
    """Decide the output file and check it, before loading a model.

    ``size`` is the source (width, height); without it only the file header is
    read. Raises ``OutputExists`` for on-exists=skip and ``click.UsageError``
    when the format cannot hold the result.
    """
    from .io_utils import ImageMeta
    from .io_utils import source_bits as file_bits
    from .models import effective_model

    src, out = Path(cfg.input), Path(cfg.output)  # type: ignore[arg-type]
    if size is None:
        size = probe_image_size(src)
    if source_bits is None:
        source_bits = file_bits(src)
    x0, y0, x1, y1 = crop_box(cfg, *size)
    scale, tw, th = resolve_scale_and_targets(cfg, x1 - x0, y1 - y0)
    bits = resolve_output_bit_depth(cfg.bit_depth, ImageMeta(source_bit_depth=source_bits))
    if bits != 16:
        try:
            check_output_format(cfg.format, tw, th)
        except ValueError as exc:
            raise click.UsageError(str(exc)) from exc
    suffix = output_extension(cfg.format, tw, th, bits)
    if cfg.name_pattern is None:
        dest = out.with_suffix(suffix)
        if not cfg.replace_input and dest.exists() and dest.samefile(src):
            raise click.UsageError(
                f"Input and output are the same file ({dest.name}). "
                "Choose another output name, or use --on-exists overwrite to replace it."
            )
        return dest
    resolved = resolve_output_path(
        out.parent if out.suffix else out,
        stem=src.stem,
        scale=scale,
        model=cfg.algorithm or effective_model(cfg),
        ext=suffix.lstrip("."),
        pattern=cfg.name_pattern,
        width=tw,
        height=th,
        final_suffix=suffix,
    )
    if resolved is None:
        raise OutputExists("Output exists and on-exists=skip")
    return resolved


def prepare_job(
    cfg: UpscaleConfig,
    *,
    on_progress: Callable[[dict], None] | None = None,
    echo: Callable[[str], None] | None = None,
) -> PreparedJob:
    if cfg.input is None or cfg.output is None:
        raise ValueError("input and output paths are required")
    validate_sizing(cfg)

    show = not cfg.quiet
    log = echo if echo is not None else (click.echo if show else (lambda _m: None))

    if show:
        log(f"Loading {cfg.input} ...")
    img, alpha, original_mode, image_meta = load_rgba_with_meta(cfg.input)
    out_bits = resolve_output_bit_depth(getattr(cfg, "bit_depth", 8), image_meta)
    # F-016: keep float01 through SR when saving 16-bit from a 16-bit source.
    if (
        out_bits == 16
        and int(getattr(image_meta, "source_bit_depth", 8) or 8) >= 16
        and not np.issubdtype(img.dtype, np.floating)
    ):
        img, alpha, original_mode, image_meta = load_rgba_with_meta(
            cfg.input, prefer_float01=True
        )
    if cfg.output_dpi:
        image_meta.info["dpi"] = (cfg.output_dpi, cfg.output_dpi)
    cfg.image_meta = image_meta
    H, W = img.shape[:2]

    out_path = plan_output(
        cfg, (W, H), source_bits=int(getattr(image_meta, "source_bit_depth", 8) or 8)
    )
    if cfg.crop is not None:
        x0, y0, x1, y1 = crop_box(cfg, W, H)
        img = img[y0:y1, x0:x1].copy()
        if alpha is not None:
            alpha = alpha[y0:y1, x0:x1].copy()
        H, W = img.shape[:2]

    scale, target_w, target_h = resolve_scale_and_targets(cfg, W, H)
    if scale < 1.0 and show:
        log(f"Scale {scale:.3f}x is a downscale — applying Lanczos only.")

    filters = cfg.filters if cfg.filters is not None else FilterSettings.model_validate({})
    if on_progress and any_pre_filters(filters):
        on_progress({"type": "pre_filters", "pct": 0.01, "message": "Applying filters…"})
    img = apply_pre_filters(img, filters)
    unpadded = img
    content_h, content_w = img.shape[:2]
    # Recompute targets from content after filters (same size).
    scale, target_w, target_h = resolve_scale_and_targets(cfg, content_w, content_h)

    pad = 16 if filters.seamless else 0
    if pad:
        img = wrap_seamless(img, pad)
        # Keep alpha geometry aligned with RGB when SR-alpha is used.
        if alpha is not None:
            alpha = wrap_seamless(alpha, pad)

    return PreparedJob(
        cfg=cfg,
        img=img,
        alpha=alpha,
        original_mode=original_mode,
        image_meta=image_meta,
        content_w=content_w,
        content_h=content_h,
        unpadded=unpadded,
        scale=scale,
        target_w=target_w,
        target_h=target_h,
        pad=pad,
        filters=filters,
        show=show,
        log=log,
        out_path=out_path,
    )


def apply_strength(
    result: np.ndarray,
    unpadded: np.ndarray,
    target_w: int,
    target_h: int,
    strength: float,
) -> np.ndarray:
    if strength is None or strength >= 1.0:
        return result
    a = float(np.clip(strength, 0.0, 1.0))
    is_float = np.issubdtype(result.dtype, np.floating)
    out = np.empty_like(result, dtype=np.float32 if is_float else np.uint8)
    for y0, y1 in bands(target_h):
        mix = lanczos_rows(unpadded, target_w, target_h, y0, y1).astype(np.float32)
        mix *= 1.0 - a
        mix += result[y0:y1].astype(np.float32) * a
        if is_float:
            np.clip(mix, 0.0, 1.0, out=mix)
        else:
            np.clip(np.rint(mix, out=mix), 0, 255, out=mix)
        out[y0:y1] = mix
    return out


def finalize_result(
    prep: PreparedJob,
    result: np.ndarray,
    *,
    on_progress: Callable[[dict], None] | None = None,
    out_alpha: np.ndarray | None = None,
) -> Path:
    """Unwrap seamless → strength → post-filters → exact size → save."""
    cfg = prep.cfg
    pad = prep.pad
    margins: tuple[int, int] | None = None
    if pad:
        margins = seamless_unwrap_margins(
            result, prep.content_w, prep.content_h, pad
        )
        result = unwrap_seamless(result, pad, margins=margins)

    # Exact W×H (or scale-derived targets)
    if result.shape[1] != prep.target_w or result.shape[0] != prep.target_h:
        result = lanczos_resize(result, prep.target_w, prep.target_h)

    result = apply_strength(
        result, prep.unpadded, prep.target_w, prep.target_h, cfg.strength
    )

    if on_progress and any_post_filters(prep.filters):
        on_progress({"type": "filters", "pct": 0.97, "message": "Applying filters…"})
    result = apply_post_filters(result, prep.filters)

    if out_alpha is None:
        out_alpha = prep.alpha
    if out_alpha is not None and prep.original_mode in ("RGBA", "LA"):
        a = np.asarray(out_alpha)
        if a.ndim == 3:
            a = a[:, :, 0]
        # Keep float / uint16 alpha: save_image converts to the output depth.
        a = np.ascontiguousarray(a)
        if pad:
            padded_h = prep.content_h + 2 * pad
            padded_w = prep.content_w + 2 * pad
            if a.shape[0] == padded_h and a.shape[1] == padded_w:
                # Still at padded input resolution (classical / Lanczos alpha).
                a = unwrap_seamless(a, pad, margins=(pad, pad))
            elif margins is not None:
                # SR'd to padded output size — use the same margins as RGB.
                a = unwrap_seamless(a, pad, margins=margins)
        if a.shape[:2] != result.shape[:2]:
            a = lanczos_resize(a, result.shape[1], result.shape[0])
        out_alpha = a

    if on_progress:
        on_progress({"type": "writing", "pct": 0.99, "message": "Writing output…"})

    out_path = prep.out_path
    if (
        cfg.name_pattern is not None
        and cfg.name_pattern.on_exists == OnExists.number
        and out_path.exists()
    ):
        # Another run took the name while this one was working.
        out_path = plan_output(cfg)

    actual_path = save_image(
        result,
        out_path,
        prep.original_mode,
        out_alpha,
        cfg.tiff_compression,
        fmt=cfg.format,
        quality=cfg.quality,
        meta=prep.image_meta,
        bit_depth=cfg.bit_depth,
        keep_exif=cfg.keep_metadata,
    )
    if cfg.keep_metadata:
        st = Path(cfg.input).stat()  # type: ignore[arg-type]
        os.utime(actual_path, ns=(st.st_atime_ns, st.st_mtime_ns))
    if cfg.preview_path is not None:
        with_alpha = out_alpha if prep.original_mode in ("RGBA", "LA") else None
        write_preview_array(result, with_alpha, cfg.preview_path, max_edge=4096)
    export = cfg.export_tiles
    if export:
        kind = str(export).lower()
        if kind == "dzi":
            from .dzi import export_dzi

            dzi_path = export_dzi(result, actual_path)
            if prep.show:
                prep.log(f"DZI → {dzi_path}")
        elif kind == "xyz":
            from .dzi import export_xyz

            xyz_path = export_xyz(result, actual_path)
            if prep.show:
                prep.log(f"XYZ tiles → {xyz_path}")
    if prep.show:
        out_h, out_w = result.shape[:2]
        prep.log(f"Saved {out_w}×{out_h} → {actual_path}")
    return actual_path

"""Pre/post image filters for the upscale pipeline."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from .rows import bands, map_rows
from .schema import FilterSettings

# Every filter takes uint8, or float in 0..1 (the 16-bit path), and returns the same kind.


def apply_pre_filters(img: np.ndarray, settings: FilterSettings) -> np.ndarray:
    """Denoise / JPEG clean / deblur before the model."""
    out = img
    if settings.jpeg_clean > 0:
        out = _jpeg_clean(out, settings.jpeg_clean)
    if settings.pre_denoise > 0:
        out = _denoise(out, settings.pre_denoise)
    if settings.deblur > 0:
        out = _deblur(out, settings.deblur)
    return out


def apply_post_filters(img: np.ndarray, settings: FilterSettings) -> np.ndarray:
    """Edge enhance / grain / color / halo reduce after the model."""
    out = img
    if settings.edge > 0:
        out = _edge_enhance(out, settings.edge)
    if settings.halo_reduce > 0:
        out = _halo_reduce(out, settings.halo_reduce)
    if settings.color_contrast > 0:
        out = _color_contrast(out, settings.color_contrast)
    if settings.grain > 0:
        out = _film_grain(out, settings.grain)
    return out


def estimate_time_factor(settings: FilterSettings) -> float:
    """Rough multiplier for time estimates when filters are on."""
    f = 1.0
    if settings.pre_denoise > 0:
        f += 0.05 * settings.pre_denoise
    if settings.jpeg_clean > 0:
        f += 0.08 * settings.jpeg_clean
    if settings.deblur > 0:
        f += 0.06 * settings.deblur
    if settings.edge > 0:
        f += 0.03 * settings.edge
    if settings.grain > 0:
        f += 0.02 * settings.grain
    if settings.color_contrast > 0:
        f += 0.02 * settings.color_contrast
    if settings.halo_reduce > 0:
        f += 0.04 * settings.halo_reduce
    return f


def any_pre_filters(settings: FilterSettings) -> bool:
    return (
        settings.pre_denoise > 0
        or settings.jpeg_clean > 0
        or settings.deblur > 0
    )


def any_post_filters(settings: FilterSettings) -> bool:
    return (
        settings.edge > 0
        or settings.grain > 0
        or settings.color_contrast > 0
        or settings.halo_reduce > 0
    )


def _is_float(img: np.ndarray) -> bool:
    return np.issubdtype(img.dtype, np.floating)


def _planes(img: np.ndarray, fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Apply ``fn`` to each colour plane of a float image."""
    if img.ndim == 2:
        return fn(img)
    return np.stack([fn(img[:, :, c]) for c in range(img.shape[2])], axis=-1)


def _pil_float(img: np.ndarray, pil_filter: ImageFilter.Filter) -> np.ndarray:
    def plane(p: np.ndarray) -> np.ndarray:
        src = Image.fromarray(np.ascontiguousarray(p, dtype=np.float32), mode="F")
        return np.asarray(src.filter(pil_filter))

    return _planes(img, plane)


def _gaussian(img: np.ndarray, radius: float) -> np.ndarray:
    """Gaussian blur of a float image (Pillow's works on 8 bits only)."""
    reach = max(1, round(3 * radius))
    weights = np.exp(-0.5 * (np.arange(-reach, reach + 1) / radius) ** 2)
    weights = (weights / weights.sum()).astype(np.float32)
    out = np.asarray(img, dtype=np.float32)
    for axis in (0, 1):
        n = out.shape[axis]
        pad = [(reach, reach) if a == axis else (0, 0) for a in range(out.ndim)]
        padded = np.pad(out, pad, mode="edge")
        out = np.zeros_like(out)
        for k, weight in enumerate(weights):
            out += weight * padded.take(range(k, k + n), axis=axis)
    return out


def _mix(a: np.ndarray, b: np.ndarray, amount: float) -> np.ndarray:
    """``a`` to ``b`` by ``amount``, for float images in 0..1."""
    out = a + (b - a) * np.float32(amount)
    return np.clip(out, 0.0, 1.0, out=out).astype(np.float32, copy=False)


def _denoise(img: np.ndarray, amount: float) -> np.ndarray:
    radius = max(0.5, 2.0 * amount)
    a = float(np.clip(amount, 0, 1))
    if _is_float(img):
        return _mix(img, _gaussian(img, radius), a * 0.6)
    pil = Image.fromarray(img)
    blurred = pil.filter(ImageFilter.GaussianBlur(radius=radius))
    mix = Image.blend(pil, blurred, a * 0.6)
    return np.array(mix, dtype=np.uint8)


def _jpeg_clean(img: np.ndarray, amount: float) -> np.ndarray:
    # Mild bilateral-like: median then blend
    median = ImageFilter.MedianFilter(size=3 if amount < 0.7 else 5)
    a = float(np.clip(amount, 0, 1))
    if _is_float(img):
        return _mix(img, _pil_float(img, median), a * 0.7)
    pil = Image.fromarray(img)
    return np.array(Image.blend(pil, pil.filter(median), a * 0.7), dtype=np.uint8)


def _deblur(img: np.ndarray, amount: float) -> np.ndarray:
    """Unsharp-mask style sharpening before SR (helps soft / motion-soft sources)."""
    a = float(np.clip(amount, 0, 1))
    radius = 1.0 + 1.5 * a
    percent = int(80 + 120 * a)
    if _is_float(img):
        detail = img - _gaussian(img, radius)
        detail[np.abs(detail) < 2 / 255] = 0  # same threshold as below
        sharp = np.clip(img + detail * np.float32(percent / 100), 0.0, 1.0)
        return _mix(img, sharp, a * 0.85)
    pil = Image.fromarray(img)
    sharp_pil = pil.filter(ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=2))
    return np.array(Image.blend(pil, sharp_pil, a * 0.85), dtype=np.uint8)


def _edge_float(rows: np.ndarray, centre: float) -> np.ndarray:
    """Pillow's EDGE_ENHANCE kernels: ``centre`` in the middle, -1 around, border kept."""
    out = np.array(rows, dtype=np.float32)
    if min(rows.shape[:2]) < 3:
        return out
    ring = np.zeros_like(out[1:-1, 1:-1])
    h, w = rows.shape[:2]
    for dy in range(3):
        for dx in range(3):
            if (dy, dx) != (1, 1):
                ring += rows[dy : h - 2 + dy, dx : w - 2 + dx]
    out[1:-1, 1:-1] = (centre * rows[1:-1, 1:-1] - ring) / (centre - 8)
    return np.clip(out, 0.0, 1.0, out=out)


def _edge_enhance(img: np.ndarray, amount: float) -> np.ndarray:
    more = amount > 0.5
    kernel = ImageFilter.EDGE_ENHANCE_MORE if more else ImageFilter.EDGE_ENHANCE
    a = float(np.clip(amount, 0, 1))
    as_float = _is_float(img)

    def band(rows: np.ndarray) -> np.ndarray:
        if as_float:
            return _mix(rows, _edge_float(rows, 9.0 if more else 10.0), a)
        pil = Image.fromarray(rows)
        return np.asarray(Image.blend(pil, pil.filter(kernel), a))

    return map_rows(img, band, context=1)


def _film_grain(img: np.ndarray, amount: float) -> np.ndarray:
    rng = np.random.default_rng(0)  # drawn row by row, so bands do not change the pattern
    as_float = _is_float(img)

    def band(rows: np.ndarray) -> np.ndarray:
        out = rng.normal(0, 12.0 * amount, rows.shape).astype(np.float32)
        if as_float:
            out /= 255.0
            out += rows
            return np.clip(out, 0.0, 1.0, out=out)
        out += rows
        return np.clip(np.rint(out, out=out), 0, 255, out=out).astype(np.uint8)

    return map_rows(img, band)


_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _color_contrast(img: np.ndarray, amount: float) -> np.ndarray:
    """Mild color + contrast boost after SR (0 = identity, 1 = strong)."""
    a = float(np.clip(amount, 0, 1))
    # Enhance factors: 1.0 = unchanged; map amount → up to ~1.35
    factor = 1.0 + 0.35 * a
    colour = 1.0 + 0.25 * a
    pixels = img.shape[0] * img.shape[1]
    # Contrast pivots around the mean brightness of the whole image.
    if _is_float(img):
        pivot = sum(float((img[y0:y1] @ _LUMA).sum()) for y0, y1 in bands(img.shape[0])) / pixels

        def float_band(rows: np.ndarray) -> np.ndarray:
            out = np.clip(pivot + (rows - np.float32(pivot)) * np.float32(factor), 0.0, 1.0)
            return _mix((out @ _LUMA)[:, :, None], out, colour)

        return map_rows(img, float_band)

    total = sum(
        int(np.asarray(Image.fromarray(img[y0:y1]).convert("L")).sum(dtype=np.int64))
        for y0, y1 in bands(img.shape[0])
    )
    mean = int(total / pixels + 0.5)

    def band(rows: np.ndarray) -> np.ndarray:
        pil = Image.fromarray(rows)
        flat = Image.new("L", pil.size, mean).convert(pil.mode)
        pil = Image.blend(flat, pil, factor)
        return np.asarray(ImageEnhance.Color(pil).enhance(colour))

    return map_rows(img, band)


def _halo_reduce(img: np.ndarray, amount: float) -> np.ndarray:
    """Pull bright/dark overshoots toward a median neighborhood (reduces ringing)."""
    a = float(np.clip(amount, 0, 1))
    median = ImageFilter.MedianFilter(size=3)
    as_float = _is_float(img)
    limit = 40.0 / 255.0 if as_float else 40.0

    def band(rows: np.ndarray) -> np.ndarray:
        if as_float:
            soft = _pil_float(rows, median)
        else:
            soft = np.asarray(Image.fromarray(rows).filter(median), dtype=np.float32)
        src = rows.astype(np.float32)
        # Where |src - median| is large, blend toward the median.
        strength = np.clip(np.abs(src - soft) / limit, 0.0, 1.0) * a * 0.75
        out = soft * strength + src * (1.0 - strength)
        if as_float:
            return np.clip(out, 0.0, 1.0, out=out)
        return np.clip(np.rint(out, out=out), 0, 255, out=out).astype(np.uint8)

    return map_rows(img, band, context=1)


def wrap_seamless(img: np.ndarray, pad: int) -> np.ndarray:
    """Pad image with wraparound for seamless texture mode."""
    if pad <= 0:
        return img
    if img.ndim == 2:
        return np.pad(img, ((pad, pad), (pad, pad)), mode="wrap")
    return np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="wrap")


def unwrap_seamless(
    img: np.ndarray,
    pad: int,
    scale: int | None = None,
    *,
    margins: tuple[int, int] | None = None,
) -> np.ndarray:
    """Crop wrap pad from an upscaled (or padded) image.

    Prefer ``margins=(pad_y, pad_x)`` in output pixels. Integer ``scale`` is
    kept for callers that still pass ``pad * factor``.
    """
    if pad <= 0:
        return img
    if margins is not None:
        py, px = margins
    elif scale is not None:
        py = px = int(pad) * int(scale)
    else:
        raise TypeError("unwrap_seamless requires scale or margins")
    if py <= 0 and px <= 0:
        return img
    h, w = img.shape[:2]
    y0, y1 = py, h - py
    x0, x1 = px, w - px
    if y1 <= y0 or x1 <= x0:
        return img
    return img[y0:y1, x0:x1]

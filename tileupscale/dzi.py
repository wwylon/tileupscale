"""Deep Zoom Image (DZI) pyramid export for huge outputs."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image


def export_dzi(
    rgb: np.ndarray,
    output_path: Path,
    *,
    tile_size: int = 256,
    overlap: int = 0,
    fmt: str = "jpg",
    quality: int = 90,
) -> Path:
    """Write ``{stem}.dzi`` + ``{stem}_files/{level}/{col}_{row}.{fmt}`` next to output.

    ``output_path`` is the primary upscale result path; the DZI sidecar uses the same stem.
    """
    path = Path(output_path)
    stem = path.with_suffix("").name
    parent = path.parent
    dzi_path = parent / f"{stem}.dzi"
    files_dir = parent / f"{stem}_files"

    arr = np.ascontiguousarray(rgb)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            info = np.iinfo(arr.dtype)
            arr = (arr.astype(np.float32) / float(max(info.max, 1)) * 255.0).astype(np.uint8)

    h, w = arr.shape[:2]
    max_level = int(math.ceil(math.log2(max(w, h)))) if max(w, h) > 1 else 0
    # Deep Zoom levels: 0 = 1×1 up to max_level = full resolution
    files_dir.mkdir(parents=True, exist_ok=True)

    for level in range(max_level + 1):
        scale = 2 ** (max_level - level)
        lw = max(1, int(math.ceil(w / scale)))
        lh = max(1, int(math.ceil(h / scale)))
        level_dir = files_dir / str(level)
        level_dir.mkdir(parents=True, exist_ok=True)
        if scale == 1:
            level_img = Image.fromarray(arr, mode="RGB")
        else:
            level_img = Image.fromarray(arr, mode="RGB").resize(
                (lw, lh), Image.Resampling.LANCZOS
            )
        cols = int(math.ceil(lw / tile_size))
        rows = int(math.ceil(lh / tile_size))
        for row in range(rows):
            for col in range(cols):
                x0 = col * tile_size
                y0 = row * tile_size
                x1 = min(lw, x0 + tile_size)
                y1 = min(lh, y0 + tile_size)
                # overlap expands crop (Deep Zoom convention)
                cx0 = max(0, x0 - overlap)
                cy0 = max(0, y0 - overlap)
                cx1 = min(lw, x1 + overlap)
                cy1 = min(lh, y1 + overlap)
                tile = level_img.crop((cx0, cy0, cx1, cy1))
                tile_path = level_dir / f"{col}_{row}.{fmt}"
                if fmt.lower() in ("jpg", "jpeg"):
                    tile.save(tile_path, format="JPEG", quality=quality)
                else:
                    tile.save(tile_path, format="PNG")

    dzi_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<Image TileSize="{tile_size}" Overlap="{overlap}" Format="{fmt}" '
        'xmlns="http://schemas.microsoft.com/deepzoom/2008">\n'
        f'  <Size Width="{w}" Height="{h}"/>\n'
        "</Image>\n"
    )
    dzi_path.write_text(dzi_xml, encoding="utf-8")
    return dzi_path


def export_xyz(
    rgb: np.ndarray,
    output_path: Path,
    *,
    tile_size: int = 256,
    fmt: str = "png",
    quality: int = 90,
) -> Path:
    """Write a simple ``{stem}_xyz/{z}/{x}/{y}.{fmt}`` pyramid (C-004).

    Zoom 0 is the full image as a single tile grid; higher ``z`` are downscaled
    by powers of two (web-map style, origin top-left).
    """
    path = Path(output_path)
    stem = path.with_suffix("").name
    root = path.parent / f"{stem}_xyz"

    arr = np.ascontiguousarray(rgb)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            info = np.iinfo(arr.dtype)
            arr = (arr.astype(np.float32) / float(max(info.max, 1)) * 255.0).astype(
                np.uint8
            )

    h, w = arr.shape[:2]
    max_level = int(math.ceil(math.log2(max(w, h) / tile_size))) if max(w, h) > tile_size else 0
    root.mkdir(parents=True, exist_ok=True)

    for z in range(max_level + 1):
        scale = 2 ** (max_level - z)
        lw = max(1, int(math.ceil(w / scale)))
        lh = max(1, int(math.ceil(h / scale)))
        level_dir = root / str(z)
        level_dir.mkdir(parents=True, exist_ok=True)
        if scale == 1:
            level_img = Image.fromarray(arr, mode="RGB")
        else:
            level_img = Image.fromarray(arr, mode="RGB").resize(
                (lw, lh), Image.Resampling.LANCZOS
            )
        cols = int(math.ceil(lw / tile_size))
        rows = int(math.ceil(lh / tile_size))
        for y in range(rows):
            for x in range(cols):
                x0 = x * tile_size
                y0 = y * tile_size
                x1 = min(lw, x0 + tile_size)
                y1 = min(lh, y0 + tile_size)
                tile = level_img.crop((x0, y0, x1, y1))
                tile_path = level_dir / str(x) / f"{y}.{fmt}"
                tile_path.parent.mkdir(parents=True, exist_ok=True)
                if fmt.lower() in ("jpg", "jpeg"):
                    tile.save(tile_path, format="JPEG", quality=quality)
                else:
                    tile.save(tile_path, format="PNG")
    return root

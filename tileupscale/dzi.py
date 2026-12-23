"""Deep Zoom Image (DZI) pyramid export for huge outputs."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from .io_utils import to_uint8


def _rgb_image(rgb: np.ndarray) -> Image.Image:
    arr = np.ascontiguousarray(rgb)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    return Image.fromarray(np.ascontiguousarray(to_uint8(arr[:, :, :3])), mode="RGB")


def _write_levels(
    image: Image.Image,
    levels: int,
    tile_size: int,
    overlap: int,
    quality: int,
    fmt: str,
    tile_path: Callable[[int, int, int], Path],
) -> None:
    """Write tiles for ``levels`` + 1 zoom levels; ``tile_path(level, col, row)`` names them.

    Each level is made from the one above it, which is a quarter of the work each time.
    """
    w, h = image.size
    for level in range(levels, -1, -1):
        scale = 2 ** (levels - level)
        lw, lh = max(1, math.ceil(w / scale)), max(1, math.ceil(h / scale))
        if image.size != (lw, lh):
            image = image.resize((lw, lh), Image.Resampling.LANCZOS)
        for row in range(math.ceil(lh / tile_size)):
            for col in range(math.ceil(lw / tile_size)):
                # Deep Zoom: the overlap widens the crop on every side that has a neighbour.
                box = (
                    max(0, col * tile_size - overlap),
                    max(0, row * tile_size - overlap),
                    min(lw, (col + 1) * tile_size + overlap),
                    min(lh, (row + 1) * tile_size + overlap),
                )
                path = tile_path(level, col, row)
                path.parent.mkdir(parents=True, exist_ok=True)
                tile = image.crop(box)
                if fmt.lower() in ("jpg", "jpeg"):
                    tile.save(path, format="JPEG", quality=quality)
                else:
                    tile.save(path, format="PNG")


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
    files = path.parent / f"{path.stem}_files"
    image = _rgb_image(rgb)
    w, h = image.size
    # Deep Zoom levels: 0 = 1×1 up to the full resolution
    levels = math.ceil(math.log2(max(w, h))) if max(w, h) > 1 else 0
    _write_levels(
        image, levels, tile_size, overlap, quality, fmt,
        lambda level, col, row: files / str(level) / f"{col}_{row}.{fmt}",
    )
    dzi_path = path.parent / f"{path.stem}.dzi"
    dzi_path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<Image TileSize="{tile_size}" Overlap="{overlap}" Format="{fmt}" '
        'xmlns="http://schemas.microsoft.com/deepzoom/2008">\n'
        f'  <Size Width="{w}" Height="{h}"/>\n'
        "</Image>\n",
        encoding="utf-8",
    )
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

    Zoom 0 shows the whole image; each higher ``z`` doubles the size (origin top-left).
    """
    path = Path(output_path)
    root = path.parent / f"{path.stem}_xyz"
    image = _rgb_image(rgb)
    edge = max(image.size)
    levels = math.ceil(math.log2(edge / tile_size)) if edge > tile_size else 0
    _write_levels(
        image, levels, tile_size, 0, quality, fmt,
        lambda z, x, y: root / str(z) / str(x) / f"{y}.{fmt}",
    )
    return root

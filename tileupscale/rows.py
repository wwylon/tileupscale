"""Row-banded image operations: extra memory stays small whatever the image size.

Every function gives the same pixels as working on the whole image at once (Lanczos
may differ by one level where the band offset changes float rounding).
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

BAND_ROWS = 256
_THREADS = max(1, min(4, os.cpu_count() or 1))  # Pillow releases the GIL while resizing


def bands(height: int, rows: int = BAND_ROWS) -> list[tuple[int, int]]:
    """``(y0, y1)`` pairs that cover ``height`` rows."""
    return [(y, min(height, y + rows)) for y in range(0, height, rows)]


def _two_pass(im: Image.Image, size: tuple[int, int], box) -> Image.Image:
    """Width first, then height. Pillow 13 picks the order from the image shape, so two bands
    of one image could be resized in a different order and not match where they meet."""
    lanczos = Image.Resampling.LANCZOS
    if im.width != size[0]:
        im = im.resize((size[0], im.height), lanczos)
    return im.resize(size, lanczos, box=(0.0, box[1], float(size[0]), box[3]))


def _pil_lanczos(rows: np.ndarray, size: tuple[int, int], box) -> np.ndarray:
    if rows.dtype == np.uint8:
        im = Image.fromarray(np.ascontiguousarray(rows))
        return np.asarray(_two_pass(im, size, box))
    # Pillow has no float RGB mode: one plane at a time.
    planes = rows[:, :, None] if rows.ndim == 2 else rows
    out = np.empty((size[1], size[0], planes.shape[2]), dtype=np.float32)
    for c in range(planes.shape[2]):
        im = Image.fromarray(np.ascontiguousarray(planes[:, :, c], dtype=np.float32), mode="F")
        out[:, :, c] = np.asarray(_two_pass(im, size, box))
    np.clip(out, 0.0, 1.0, out=out)  # Lanczos ringing
    return out[:, :, 0] if rows.ndim == 2 else out


def source_rows(src_h: int, out_h: int, y0: int, y1: int) -> tuple[int, int]:
    """Source rows needed to compute output rows ``y0:y1`` with Lanczos."""
    step = src_h / out_h
    reach = 3.0 * max(1.0, step) + 2.0
    return max(0, math.floor(y0 * step - reach)), min(src_h, math.ceil(y1 * step + reach))


def _lanczos_band(
    rows: np.ndarray, first: int, src_h: int, out_w: int, out_h: int, y0: int, y1: int
) -> np.ndarray:
    """Output rows ``y0:y1``; ``rows`` holds source rows starting at ``first``."""
    step = src_h / out_h
    top = max(0.0, y0 * step - first)
    bottom = min(float(rows.shape[0]), y1 * step - first)
    return _pil_lanczos(rows, (out_w, y1 - y0), (0.0, top, float(rows.shape[1]), bottom))


def lanczos_rows(src: np.ndarray, out_w: int, out_h: int, y0: int, y1: int) -> np.ndarray:
    """Rows ``y0:y1`` of ``src`` resized to ``out_w`` x ``out_h``."""
    r0, r1 = source_rows(src.shape[0], out_h, y0, y1)
    return _lanczos_band(src[r0:r1], r0, src.shape[0], out_w, out_h, y0, y1)


def _work_dtype(src: np.ndarray) -> type:
    return np.float32 if np.issubdtype(src.dtype, np.floating) else np.uint8


def lanczos_resize(src: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Lanczos resize that never copies the whole source (it may be a memmap)."""
    if src.ndim == 3 and src.shape[2] == 1:
        return lanczos_resize(src[:, :, 0], out_w, out_h)[:, :, None]
    out = np.empty((out_h, out_w, *src.shape[2:]), dtype=_work_dtype(src))

    def fill(band: tuple[int, int]) -> None:
        out[band[0] : band[1]] = lanczos_rows(src, out_w, out_h, *band)

    todo = bands(out_h)
    if len(todo) == 1:
        fill(todo[0])
        return out
    with ThreadPoolExecutor(_THREADS) as pool:
        list(pool.map(fill, todo))
    return out


class LanczosStream:
    """Resize rows as they are produced, so the full-size image never exists in memory."""

    def __init__(
        self, src_w: int, src_h: int, out_w: int, out_h: int, channels: int, dtype
    ) -> None:
        self._src_h, self._out_w, self._out_h = src_h, out_w, out_h
        self.result = np.empty((out_h, out_w, channels), dtype=dtype)
        self._empty = np.empty((0, src_w, channels), dtype=dtype)
        self.reset()

    def reset(self) -> None:
        """Start over (a pass is restarted after an out-of-memory error)."""
        self._rows, self._first, self._next = self._empty, 0, 0

    def write(self, rows: np.ndarray) -> None:
        """Append the next source rows and finish every output band they complete."""
        self._rows = np.concatenate([self._rows, rows])
        have = self._first + self._rows.shape[0]
        while self._next < self._out_h:
            y0, y1 = self._next, min(self._out_h, self._next + BAND_ROWS)
            r0, r1 = source_rows(self._src_h, self._out_h, y0, y1)
            if r1 > have:
                break
            a, b = r0 - self._first, r1 - self._first
            self.result[y0:y1] = _lanczos_band(
                self._rows[a:b], r0, self._src_h, self._out_w, self._out_h, y0, y1
            )
            self._next = y1
        if self._next < self._out_h:
            keep = source_rows(self._src_h, self._out_h, self._next, self._next + 1)[0]
            if keep > self._first:
                self._rows = self._rows[keep - self._first :].copy()
                self._first = keep
        else:
            self._rows, self._first = self._empty, have


def map_rows(
    img: np.ndarray, fn: Callable[[np.ndarray], np.ndarray], *, context: int = 0
) -> np.ndarray:
    """Apply ``fn`` band by band into a new array.

    ``context`` neighbour rows are added on both sides for filters that look around.
    """
    out = np.empty_like(img)
    height = img.shape[0]
    for y0, y1 in bands(height):
        a, b = max(0, y0 - context), min(height, y1 + context)
        out[y0:y1] = fn(img[a:b])[y0 - a : y1 - a]
    return out

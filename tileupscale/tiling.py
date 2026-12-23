"""Feather-blended overlapping tiled inference with strip accumulation."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from .memmap_util import close_memmap

# LRU cache: (h, w, overlap, feather flags...) -> mask
_MASK_CACHE: OrderedDict[tuple, np.ndarray] = OrderedDict()
_MASK_CACHE_MAX = 64
_MASK_CACHE_LOCK = threading.Lock()


def make_tile_weight(
    h: int,
    w: int,
    overlap: int,
    *,
    feather_top: bool = True,
    feather_bottom: bool = True,
    feather_left: bool = True,
    feather_right: bool = True,
) -> np.ndarray:
    """
    2D linear ramp weight: 0 at feathered edges, 1 at interior.
    Image-border sides should pass feather_*=False so border pixels keep weight 1.
    Returns float32 array of shape (h, w).
    """
    key = (h, w, overlap, feather_top, feather_bottom, feather_left, feather_right)
    with _MASK_CACHE_LOCK:
        cached = _MASK_CACHE.get(key)
        if cached is not None:
            _MASK_CACHE.move_to_end(key)
            return cached

    ramp_h = np.ones(h, dtype=np.float32)
    ramp_w = np.ones(w, dtype=np.float32)

    if overlap > 0:
        n_h = min(overlap, h // 2)
        n_w = min(overlap, w // 2)
        if n_h > 0:
            ramp = np.linspace(0.0, 1.0, n_h, endpoint=False, dtype=np.float32)
            if feather_top:
                ramp_h[:n_h] = ramp
            if feather_bottom:
                ramp_h[-n_h:] = ramp[::-1]
        if n_w > 0:
            ramp = np.linspace(0.0, 1.0, n_w, endpoint=False, dtype=np.float32)
            if feather_left:
                ramp_w[:n_w] = ramp
            if feather_right:
                ramp_w[-n_w:] = ramp[::-1]

    mask = np.outer(ramp_h, ramp_w)
    with _MASK_CACHE_LOCK:
        _MASK_CACHE[key] = mask
        while len(_MASK_CACHE) > _MASK_CACHE_MAX:
            _MASK_CACHE.popitem(last=False)
    return mask


def clear_mask_cache() -> None:
    with _MASK_CACHE_LOCK:
        _MASK_CACHE.clear()


def _tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    """Compute tile start coordinates that cover [0, length) with given overlap."""
    step = max(1, tile - overlap)
    starts = list(range(0, length - overlap, step))
    if not starts or starts[-1] + tile < length:
        starts.append(max(0, length - tile))
    out: list[int] = []
    for s in starts:
        if not out or out[-1] != s:
            out.append(s)
    return out


class JobCancelled(Exception):
    """Raised when cancel_event is set between tiles."""


def check_cancel(cancel_event: Any, pause_event: Any = None) -> None:
    """Raise ``JobCancelled`` when asked to stop; wait here while paused."""
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelled("cancelled")
    while pause_event is not None and pause_event.is_set():
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelled("cancelled")
        time.sleep(0.05)


# Host RAM threshold: use memmap for the output buffer above this many bytes.
DEFAULT_MEMMAP_BYTES = 512 * 1024 * 1024  # 512 MiB


class _StripBlender:
    """Weighted sum of the tiles in one band, carrying unfinished rows to the next band."""

    def __init__(self, width: int, channels: int, rows: int, *, float_out: bool) -> None:
        self._float_out = float_out
        self._allocate(rows, width, channels)
        self.carry: tuple[np.ndarray, np.ndarray] | None = None

    def _allocate(self, rows: int, width: int, channels: int) -> None:
        self._ring = np.zeros((rows, width, channels), dtype=np.float32)
        self._ring_weight = np.zeros((rows, width, 1), dtype=np.float32)

    def begin(self, top: int, bottom: int) -> None:
        rows = bottom - top
        if rows > self._ring.shape[0]:
            self._allocate(rows, self._ring.shape[1], self._ring.shape[2])
        self._top = top
        self._canvas = self._ring[:rows]
        self._weight = self._ring_weight[:rows]
        self._canvas.fill(0)
        self._weight.fill(0)
        if self.carry is not None:
            canvas, weight = self.carry
            self._canvas[: canvas.shape[0]] = canvas
            self._weight[: canvas.shape[0]] = weight
            self.carry = None

    def add(self, tile: np.ndarray, mask: np.ndarray, y: int, x: int) -> None:
        part = tile.astype(np.float32)
        tile_is_float = np.issubdtype(tile.dtype, np.floating)
        if self._float_out and not tile_is_float:
            part = part / 255.0
        elif not self._float_out and tile_is_float:
            part = part * 255.0
        part *= mask  # our own copy: no second full-tile temporary
        h, w = part.shape[:2]
        y -= self._top
        self._canvas[y : y + h, x : x + w] += part
        self._weight[y : y + h, x : x + w] += mask

    def finish(self, end: int) -> np.ndarray:
        """Return the finished rows up to ``end``; keep the rest for the next band."""
        n = end - self._top
        done = self._canvas[:n]
        np.divide(done, np.maximum(self._weight[:n], 1e-8), out=done)
        if self._float_out:
            finished = np.clip(done, 0.0, 1.0)
        else:
            # Round (not truncate), as the Torch tile path does.
            finished = np.clip(np.rint(done, out=done), 0, 255, out=done).astype(np.uint8)
        if n < self._canvas.shape[0]:
            self.carry = self._canvas[n:].copy(), self._weight[n:].copy()
        return finished


@dataclass
class _StripState:
    """Where a pass starts: from the top, or from a checkpoint."""

    flush_row: int = 0
    carry: tuple[np.ndarray, np.ndarray] | None = None
    result_path: Path | None = None


def _load_state(job_dir: Path, plan: Any, out_bytes: int, result_path: Path) -> _StripState:
    """State from a usable checkpoint, else a fresh start."""
    from .checkpoint import load_strip_checkpoint

    fresh = _StripState(result_path=result_path)
    loaded = load_strip_checkpoint(
        job_dir,
        expect_tile=plan.tile,
        expect_overlap=plan.overlap,
        expect_pass=plan.pass_index,
        expect_out_h=plan.out_h,
        expect_out_w=plan.out_w,
        expect_channels=plan.channels,
        expect_model_scale=plan.model_scale,
        expect_config_hash=plan.config_hash,
    )
    if loaded is None:
        return fresh
    meta, extras = loaded
    canvas, weight = extras.get("carry_canvas"), extras.get("carry_weight")
    if meta.flush_row <= 0:
        return fresh
    if canvas is not None and (
        canvas.ndim != 3 or canvas.shape[0] < 1 or canvas.shape[1:] != (plan.out_w, plan.channels)
    ):
        return fresh
    stored = Path(extras["result_mmap"]) if extras.get("result_mmap") else result_path
    if not stored.is_file():
        stored = result_path  # the job folder may have been moved
    if not stored.is_file() or stored.stat().st_size < out_bytes:
        return fresh
    carry = (canvas, weight) if canvas is not None and weight is not None else None
    return _StripState(flush_row=meta.flush_row, carry=carry, result_path=stored)


class _CheckpointWriter:
    """Saves progress at the first/last band, every second band, on pause, or when due."""

    def __init__(self, job_dir: Path, plan: Any, result_path: Path | None, flush_row: int) -> None:
        self._dir, self._plan, self._result_path = job_dir, plan, result_path
        self._mark(flush_row)

    def _mark(self, flush_row: int) -> None:
        self._time, self._row = time.monotonic(), flush_row

    def after_band(
        self, index: int, count: int, flush_row: int, carry: Any, paused: bool
    ) -> None:
        plan = self._plan
        flushed = max(0, flush_row - self._row) * plan.out_w * plan.channels
        if not (
            index in (0, count - 1)
            or (index + 1) % 2 == 0
            or time.monotonic() - self._time >= 30.0
            or flushed >= 64 * 1024 * 1024
            or paused
        ):
            return
        from dataclasses import replace

        from .checkpoint import save_strip_checkpoint

        canvas, weight = carry if carry is not None else (None, None)
        save_strip_checkpoint(
            self._dir,
            replace(plan, flush_row=flush_row),
            result_mmap_path=self._result_path,
            carry_canvas=canvas,
            carry_weight=weight,
            carry_top=flush_row,
        )
        self._mark(flush_row)


def _infer_tiles(
    patches: list[np.ndarray],
    infer_fn: Callable[[np.ndarray], np.ndarray],
) -> list[np.ndarray]:
    batch = getattr(infer_fn, "infer_batch", None)
    if len(patches) > 1 and batch is not None:
        return batch(patches)
    return [infer_fn(p) for p in patches]


def tiled_upscale(
    img: np.ndarray,
    infer_fn: Callable[[np.ndarray], np.ndarray],
    model_scale: int,
    tile: int,
    overlap: int,
    show_progress: bool = True,
    pass_label: str = "",
    cancel_event=None,
    pause_event=None,
    on_tile: Callable[[int, int], None] | None = None,
    *,
    job_dir=None,
    pass_index: int = 0,
    resume: bool = False,
    memmap_threshold: int = DEFAULT_MEMMAP_BYTES,
    fp16: bool = False,
    model_key: str = "",
    input_key: str = "",
    batch_size: int = 1,
    sink: Callable[[np.ndarray], None] | None = None,
    skip_tile: Callable[[int, int, int, int], bool] | None = None,
) -> np.ndarray:
    """
    Upscale `img` (uint8 HxWxC) using `infer_fn` in overlapping tiles.
    Tiles are blended with an edge-aware linear feather mask.

    Uses row-strip float accumulation so peak RAM is O(width × tile × scale)
    rather than a full-frame float canvas. Unflushed overlap is carried to the
    next band.

    When ``job_dir`` is set, the result is file-backed there and strip progress is
    checkpointed, so a later call with ``resume=True`` can continue.

    With ``sink``, finished rows go to it in order and nothing is returned (an empty
    array). ``skip_tile(y0, y1, x0, x1)`` marks tiles that need no model run, such as
    fully transparent ones; their pixels are simply repeated.
    """
    from .checkpoint import StripCheckpoint, clear_strip_checkpoint, compute_strip_config_hash

    H, W, C = img.shape
    out_H, out_W = H * model_scale, W * model_scale
    out_overlap = overlap * model_scale
    float_out = np.issubdtype(img.dtype, np.floating)
    out_dtype = np.float32 if float_out else np.uint8
    out_bytes = out_H * out_W * C * np.dtype(out_dtype).itemsize

    y_starts = _tile_starts(H, tile, overlap)
    x_starts = _tile_starts(W, tile, overlap)
    total_tiles = len(y_starts) * len(x_starts)
    # Rows are final once no later band touches them.
    band_ends = [y * model_scale for y in y_starts[1:]] + [out_H]

    plan = StripCheckpoint(
        pass_index=pass_index,
        flush_row=0,
        out_h=out_H,
        out_w=out_W,
        channels=C,
        model_scale=model_scale,
        tile=tile,
        overlap=overlap,
        config_hash=compute_strip_config_hash(
            tile=tile,
            overlap=overlap,
            pass_index=pass_index,
            model_scale=model_scale,
            out_h=out_H,
            out_w=out_W,
            channels=C,
            fp16=fp16,
            model_key=model_key,
            input_key=input_key,
        ),
    )

    state = _StripState()
    checkpoints: _CheckpointWriter | None = None
    result: np.ndarray | None = None
    if job_dir is not None:
        # Always file-backed here, so a resumed run can reopen the finished rows.
        jd = Path(job_dir)
        jd.mkdir(parents=True, exist_ok=True)
        path = jd / f"pass_{pass_index}_out.{np.dtype(out_dtype).name}.mmap"
        state = (
            _load_state(jd, plan, out_bytes, path) if resume else _StripState(result_path=path)
        )
        assert state.result_path is not None
        if state.flush_row == 0:
            state.result_path.unlink(missing_ok=True)
        result = np.memmap(
            state.result_path,
            dtype=out_dtype,
            mode="r+" if state.flush_row else "w+",
            shape=(out_H, out_W, C),
        )
        checkpoints = _CheckpointWriter(jd, plan, state.result_path, state.flush_row)
    elif sink is None:
        result = np.empty((out_H, out_W, C), dtype=out_dtype)

    flush_row = state.flush_row
    start_band = sum(1 for end in band_ends if end <= flush_row)
    pbar = tqdm(
        total=total_tiles,
        desc=f"Tiles{' ' + pass_label if pass_label else ''}",
        unit="tile",
        disable=not show_progress,
        leave=False,
    )
    pbar.update(start_band * len(x_starts))

    blender = _StripBlender(
        out_W, C, tile * model_scale + out_overlap + model_scale, float_out=float_out
    )
    blender.carry = state.carry
    step = max(1, int(batch_size))

    try:
        for yi in range(start_band, len(y_starts)):
            y0 = y_starts[yi]
            y1 = min(y0 + tile, H)
            blender.begin(
                flush_row if blender.carry is not None else min(flush_row, y0 * model_scale),
                y1 * model_scale,
            )
            columns = [(xi, x, min(x + tile, W)) for xi, x in enumerate(x_starts)]
            blank = [c for c in columns if skip_tile is not None and skip_tile(y0, y1, c[1], c[2])]
            work = [c for c in columns if c not in blank]
            groups = [work[i : i + step] for i in range(0, len(work), step)] + [[c] for c in blank]
            for group in groups:
                check_cancel(cancel_event, pause_event)
                patches = [img[y0:y1, a:b] for _xi, a, b in group]
                if group[0] in blank:
                    ups = [p.repeat(model_scale, axis=0).repeat(model_scale, axis=1) for p in patches]
                else:
                    ups = _infer_tiles(patches, infer_fn)
                for (xi, a, b), up in zip(group, ups, strict=True):
                    oh, ow = (y1 - y0) * model_scale, (b - a) * model_scale
                    if up.shape[0] != oh or up.shape[1] != ow:
                        raise ValueError(
                            f"infer_fn output shape {up.shape[:2]} != "
                            f"expected ({oh}, {ow}) for model_scale={model_scale}"
                        )
                    mask = make_tile_weight(
                        oh,
                        ow,
                        out_overlap,
                        feather_top=y0 > 0,
                        feather_bottom=y1 < H,
                        feather_left=a > 0,
                        feather_right=b < W,
                    )
                    blender.add(up, mask[:, :, None], y0 * model_scale, a * model_scale)
                    if on_tile is not None:
                        on_tile(yi * len(x_starts) + xi, total_tiles)
                    pbar.update(1)

            finished = blender.finish(band_ends[yi])
            if sink is not None:
                sink(finished)
            else:
                assert result is not None
                result[flush_row : band_ends[yi]] = finished
                if job_dir is not None:
                    result.flush()  # type: ignore[attr-defined]
            flush_row = band_ends[yi]
            if checkpoints is not None:
                checkpoints.after_band(
                    yi,
                    len(y_starts),
                    flush_row,
                    blender.carry,
                    pause_event is not None and pause_event.is_set(),
                )
    except BaseException:
        # The traceback would keep the file open, and Windows cannot delete open files.
        if job_dir is not None:
            close_memmap(result)
        raise

    pbar.close()
    if job_dir is not None:
        clear_strip_checkpoint(job_dir)
    return result if result is not None else np.empty((0, out_W, C), dtype=out_dtype)


def make_infer_fn(descriptor, device, fp16: bool):
    """Backward-compatible re-export — prefer ``backends.torch_infer.make_infer_fn``."""
    from .backends.torch_infer import make_infer_fn as _make

    return _make(descriptor, device, fp16)

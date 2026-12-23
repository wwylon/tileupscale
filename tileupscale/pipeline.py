"""Multi-pass upscale pipeline: pass calculation, pass loop, final resize."""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import re
import tempfile
import time
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

# Re-exports (callers historically imported from pipeline).
# make_infer_fn kept as module attr for tests that monkeypatch pipeline.make_infer_fn.
from .backends.torch_infer import make_infer_fn  # noqa: F401
from .geometry import compute_passes, planned_passes, resolve_model_scale
from .io_utils import lanczos_resize, to_uint8
from .memmap_util import close_memmap
from .rows import LanczosStream, bands
from .tiling import JobCancelled, tiled_upscale

__all__ = [
    "DEFAULT_DISK_INTERMEDIATE_THRESHOLD",
    "compute_passes",
    "make_infer_fn",
    "resolve_model_scale",
    "run",
    "upscale_alpha",
]

DEFAULT_DISK_INTERMEDIATE_THRESHOLD = 16000


def _is_memmap(x: np.ndarray) -> bool:
    from .memmap_util import is_memmap

    return is_memmap(x)


def _torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


# Torch, ONNX Runtime and DirectML wording. "oom" only as a word, not in "zoom".
_OOM_TEXT = re.compile(
    r"out of memory|\boom\b|failed to allocate|e_outofmemory|not enough memory", re.I
)


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    if _OOM_TEXT.search(str(exc)):
        return True
    if _torch_available():
        import torch

        if isinstance(exc, getattr(torch.cuda, "OutOfMemoryError", ())):
            return True
    return False


def _is_cuda(device: Any) -> bool:
    return _torch_available() and getattr(device, "type", None) == "cuda"


def _pass_key(img: np.ndarray, model_scale: int, fp16: bool, model_key: str, input_key: str) -> str:
    """Identifies what finished passes were made from; a stale one is not reused."""
    parts = ["pass=1", img.shape, img.dtype.name, model_scale, bool(fp16), model_key, input_key]
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:32]


def _resume_passes(
    job_dir: Path, img: np.ndarray, passes: int, key: str
) -> tuple[np.ndarray, int]:
    """Last finished pass output and how many passes it covers."""
    from .checkpoint import first_incomplete_pass, load_pass_complete

    done = first_incomplete_pass(job_dir, passes, key)
    loaded = load_pass_complete(job_dir, done, key) if done else None
    return (loaded, done) if loaded is not None else (img, 0)


def _save_pass_preview(current: np.ndarray, path: Path) -> None:
    from PIL import Image

    h, w = current.shape[:2]
    if max(h, w) > 1024:
        r = 1024 / max(h, w)
        current = lanczos_resize(current, max(1, round(w * r)), max(1, round(h * r)))
    Image.fromarray(to_uint8(np.asarray(current))).save(path)


def _spill(current: np.ndarray, folder: Path, pass_number: int) -> np.ndarray:
    """Move a large intermediate to disk and reopen it read-only."""
    shape, dtype = tuple(current.shape), current.dtype
    path = folder / f"pass_{pass_number}_spill.{dtype.name}.mmap"
    mm = np.memmap(path, dtype=dtype, mode="w+", shape=shape)
    for y0, y1 in bands(shape[0]):
        mm[y0:y1] = current[y0:y1]
    mm.flush()
    del mm
    return np.memmap(path, dtype=dtype, mode="r", shape=shape)


def run(
    img: np.ndarray,
    scale: float,
    descriptor,
    device,
    fp16: bool,
    tile: int,
    overlap: int,
    # NOTE: strength<1 with seamless-padded ``img`` blends against the padded
    # canvas. Callers that pad (engine / ONNX) must pass strength=1.0 here and
    # apply strength in finalize_result against the unpadded source.
    show_progress: bool = True,
    model_scale: int | None = None,
    disk_intermediate_threshold: int = DEFAULT_DISK_INTERMEDIATE_THRESHOLD,
    progress_callback: Callable[[str, float], None] | None = None,
    cancel_event=None,
    pause_event=None,
    strength: float = 1.0,
    job_dir: Path | None = None,
    resume_from_checkpoint: bool = False,
    mid_pass_previews: bool = False,
    on_progress: Callable[[dict], None] | None = None,
    target_w: int | None = None,
    target_h: int | None = None,
    infer_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    strength_source: np.ndarray | None = None,
    model_key: str = "",
    input_key: str = "",
    batch_size: int = 1,
    draft: bool = False,
    blank: np.ndarray | None = None,
) -> np.ndarray:
    """
    Upscale `img` by `scale` using chained SR passes at `model_scale`.
    Final Lanczos resize brings the output to the exact target dimensions.

    Strength blend (if strength < 1) uses ``strength_source`` or ``img``.
    Callers that unwrap seamless / apply post-filters themselves should pass
    ``strength=1.0`` and blend in finalize instead.

    ``draft`` runs one pass only. ``blank`` is a mask over ``img`` whose True areas
    are fully transparent, so tiles inside them skip the model. The caller reports the
    end of the job; this function only reports progress.
    """
    # Lazy import avoids config → pipeline → job_prep → config cycle.
    from .job_prep import apply_strength, clamp_overlap

    H, W = img.shape[:2]
    tw = target_w if target_w is not None else round(W * scale)
    th = target_h if target_h is not None else round(H * scale)
    overlap = clamp_overlap(overlap, tile)
    source = strength_source if strength_source is not None else img
    ms = model_scale if model_scale is not None else resolve_model_scale(descriptor)
    passes = planned_passes(scale, ms, draft=draft)

    if passes == 0:
        if show_progress and scale < 1.0:
            print(f"  Downscale {W}×{H} → {tw}×{th} (Lanczos)")
        out = img.copy() if (W, H) == (tw, th) else lanczos_resize(img, tw, th)
        return apply_strength(out, source, tw, th, strength)

    if infer_fn is None:
        if descriptor is None:
            raise ValueError("descriptor or infer_fn required for SR passes")
        infer_fn = make_infer_fn(descriptor, device, fp16)

    if show_progress:
        print(
            f"  {W}×{H}  →  {tw}×{th}  "
            f"({passes} pass{'es' if passes != 1 else ''} @ {ms}x, "
            f"intermediate {W * ms**passes}×{H * ms**passes})"
        )
    if _is_cuda(device):
        import torch

        torch.cuda.synchronize(device)
        if show_progress:
            free_mb = torch.cuda.mem_get_info(device)[0] // (1024 * 1024)
            print(f"  Free VRAM before run: {free_mb} MB")

    t0 = time.perf_counter()
    current: np.ndarray | None = img
    tmp_dir: tempfile.TemporaryDirectory | None = None
    key = _pass_key(img, ms, fp16, model_key, input_key)
    start_pass = 0
    if job_dir is not None:
        job_dir = Path(job_dir)
        job_dir.mkdir(parents=True, exist_ok=True)
        if resume_from_checkpoint:
            current, start_pass = _resume_passes(job_dir, img, passes, key)

    pass_bar = tqdm(
        range(start_pass, passes),
        desc="Passes",
        unit="pass",
        disable=not show_progress,
        position=0,
        initial=start_pass,
        total=passes,
    )
    # Shared by all passes: a tile size that ran out of memory is not tried again.
    limits = {"tile": tile, "batch": max(1, int(batch_size))}

    try:
        for p in pass_bar:
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelled("cancelled")
            assert current is not None
            h, w = current.shape[:2]
            step = {"pass": p + 1, "passes": passes}
            pass_bar.set_description(f"Pass {p + 1}/{passes}  ({w}×{h} → {w * ms}×{h * ms})")
            if progress_callback:
                progress_callback(f"pass {p + 1}/{passes}", p / passes)
            if on_progress:
                on_progress(
                    {
                        "type": "progress",
                        **step,
                        "pct": p / passes,
                        "message": f"pass {p + 1}/{passes}",
                    }
                )

            def on_tile(done: int, total: int, _p: int = p, _step: dict = step) -> None:
                assert on_progress is not None
                pct = (_p + (done + 1) / max(total, 1)) / passes
                on_progress({"type": "tile", **_step, "tile": done + 1, "tiles": total, "pct": pct})

            # Nothing to keep for a resume: shrink the last pass while it is produced,
            # so the oversized intermediate never exists.
            stream = None
            if job_dir is None and p == passes - 1 and (w * ms, h * ms) != (tw, th):
                dtype = np.float32 if np.issubdtype(current.dtype, np.floating) else np.uint8
                stream = LanczosStream(w * ms, h * ms, tw, th, current.shape[2], dtype)

            current = _upscale_pass(
                current,
                infer_fn,
                tile,
                overlap,
                show_progress,
                f"(pass {p + 1}/{passes})",
                model_scale=ms,
                cancel_event=cancel_event,
                pause_event=pause_event,
                on_tile=on_tile if on_progress else None,
                device=device,
                job_dir=job_dir,
                pass_index=p + 1,
                # Strip resume only applies to the first incomplete pass.
                resume=bool(resume_from_checkpoint and job_dir is not None and p == start_pass),
                fp16=fp16,
                model_key=model_key,
                input_key=input_key,
                limits=limits,
                stream=stream,
                skip_tile=_blank_tiles(blank, ms**p),
            )
            if stream is not None and current.shape[0] == 0:
                current = stream.result

            if job_dir is not None:
                from .checkpoint import save_pass_complete

                save_pass_complete(job_dir, p + 1, current, key)
                if mid_pass_previews:
                    art = job_dir / f"pass_{p + 1}.png"
                    _save_pass_preview(current, art)
                    if on_progress:
                        on_progress(
                            {
                                "type": "pass_complete",
                                **step,
                                "pct": (p + 1) / passes,
                                "artifact": str(art),
                            }
                        )

            if (
                p < passes - 1
                and 0 < disk_intermediate_threshold <= max(current.shape[:2])
                and not (job_dir is not None and _is_memmap(current))
            ):
                if job_dir is None and tmp_dir is None:
                    tmp_dir = tempfile.TemporaryDirectory(prefix="upscale_")
                folder = job_dir if job_dir is not None else Path(tmp_dir.name)  # type: ignore[union-attr]
                current = _spill(current, folder, p + 1)

        pass_bar.set_description("Done")
        pass_bar.close()

        assert current is not None
        out_h, out_w = current.shape[:2]
        if (out_w, out_h) != (tw, th):
            if show_progress:
                print(f"  Resize {out_w}×{out_h} → {tw}×{th} (Lanczos)")
            resized = lanczos_resize(current, tw, th)
            close_memmap(current)
            current = resized
        elif _is_memmap(current):
            copied = np.array(current, copy=True)
            close_memmap(current)
            current = copied

        current = apply_strength(current, source, tw, th, strength)

        vram_info = ""
        if _is_cuda(device):
            import torch

            peak_mb = torch.cuda.max_memory_allocated(device) // (1024 * 1024)
            vram_info = f", peak VRAM {peak_mb} MB"
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.empty_cache()
        if show_progress:
            print(f"  Done in {time.perf_counter() - t0:.1f}s{vram_info}")
        if progress_callback:
            progress_callback("done", 1.0)
        return current
    except BaseException:
        # Release the memmap before the temp folder is removed (Windows lock).
        close_memmap(current)
        current = None
        gc.collect()
        raise
    finally:
        if tmp_dir is not None:
            gc.collect()
            try:
                tmp_dir.cleanup()
            except OSError:
                pass


def _blank_tiles(blank: np.ndarray | None, factor: int) -> Callable[..., bool] | None:
    """``skip_tile`` for a pass whose input is ``factor`` times larger than ``blank``."""
    if blank is None:
        return None
    margin = 4  # source pixels: nothing visible may be interpolated from a skipped tile

    def skip(y0: int, y1: int, x0: int, x1: int) -> bool:
        a, b = max(0, y0 // factor - margin), -(-y1 // factor) + margin
        c, d = max(0, x0 // factor - margin), -(-x1 // factor) + margin
        return bool(blank[a:b, c:d].all())

    return skip


def _upscale_pass(
    img: np.ndarray,
    infer_fn,
    tile: int,
    overlap: int,
    show_progress: bool,
    pass_label: str,
    model_scale: int = 4,
    cancel_event=None,
    pause_event=None,
    on_tile=None,
    device=None,
    job_dir: Path | None = None,
    pass_index: int = 0,
    resume: bool = False,
    fp16: bool = False,
    model_key: str = "",
    input_key: str = "",
    batch_size: int = 1,
    limits: dict[str, int] | None = None,
    stream: LanczosStream | None = None,
    skip_tile: Callable[..., bool] | None = None,
) -> np.ndarray:
    """One pass, retried with smaller tiles (down to 128) when memory runs out.

    ``limits`` holds the tile and batch size and is updated, so later passes start
    with sizes that fit.
    """
    from .job_prep import clamp_overlap

    limits = limits if limits is not None else {"tile": tile, "batch": max(1, int(batch_size))}
    while True:
        current_tile = limits["tile"]
        try:
            return tiled_upscale(
                img,
                infer_fn,
                model_scale=model_scale,
                tile=current_tile,
                overlap=clamp_overlap(overlap, current_tile),
                show_progress=show_progress,
                pass_label=pass_label,
                cancel_event=cancel_event,
                pause_event=pause_event,
                on_tile=on_tile,
                job_dir=job_dir,
                pass_index=pass_index,
                resume=resume,
                fp16=fp16,
                model_key=model_key,
                input_key=input_key,
                batch_size=limits["batch"],
                sink=stream.write if stream is not None else None,
                skip_tile=skip_tile,
            )
        except Exception as exc:  # noqa: BLE001
            # Tiles of 128 or less, one at a time, cannot shrink further.
            if not _is_oom(exc) or (limits["batch"] == 1 and current_tile <= 128):
                raise
            if limits["batch"] > 1:
                limits["batch"] //= 2
            if current_tile > 128:
                limits["tile"] = max(128, current_tile // 2)
            warnings.warn(
                f"OOM at tile={current_tile}; retrying with tile={limits['tile']}",
                stacklevel=2,
            )
        # Outside the except block: until it ends, the exception keeps the failed
        # attempt's tensors alive and there is nothing to free.
        gc.collect()
        if _is_cuda(device):
            import torch

            torch.cuda.empty_cache()
        if stream is not None:
            stream.reset()
        resume = False  # the checkpoint was made with another tile size


def upscale_alpha(
    alpha: np.ndarray,
    scale: float,
    descriptor,
    device,
    fp16: bool,
    tile: int,
    overlap: int,
    show_progress: bool = False,
    model_scale: int | None = None,
    disk_intermediate_threshold: int = DEFAULT_DISK_INTERMEDIATE_THRESHOLD,
    cancel_event=None,
    pause_event=None,
    target_w: int | None = None,
    target_h: int | None = None,
    infer_fn=None,
) -> np.ndarray:
    """Neural SR of alpha (grayscale→RGB→mean). Prefer alpha_policy for Lanczos/default."""
    from .alpha_policy import upsample_alpha_sr

    return upsample_alpha_sr(
        alpha,
        scale=scale,
        descriptor=descriptor,
        device=device,
        fp16=fp16,
        tile=tile,
        overlap=overlap,
        show_progress=show_progress,
        model_scale=model_scale,
        disk_intermediate_threshold=disk_intermediate_threshold,
        cancel_event=cancel_event,
        pause_event=pause_event,
        target_w=target_w,
        target_h=target_h,
        infer_fn=infer_fn,
    )

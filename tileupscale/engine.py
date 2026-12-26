"""Shared upscale execution path for CLI, batch, and web UI."""

from __future__ import annotations

import gc
import os
import sys
import threading
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import click
import numpy as np

from .alpha_policy import upsample_alpha
from .backends import resolve_backend
from .config import UpscaleConfig
from .control import emit_cancelled
from .job_prep import PreparedJob, clamp_overlap, finalize_result, prepare_job
from .models import (
    _model_param_bytes,
    auto_tile_size,
    effective_model,
    ensure_model,
    half_is_safe,
    load_model,
    registry_scale,
    resolve_device,
)
from .pipeline import resolve_model_scale, run
from .run_context import build_run_kwargs, log_pass_summary, model_key, run_canvas_targets
from .tiling import JobCancelled, check_cancel
from .weight_blend import (
    blend_parameters,  # noqa: F401 — re-export for tests
    blend_secondary_into,
)


def _run_classical(
    prep: PreparedJob, on_progress: Callable[[dict], None] | None
) -> np.ndarray:
    """Torch-free classical / plugin resize of the (padded) source."""
    from .algorithms import resize_with_algorithm
    from .algorithms.classical import backend_name

    cfg = prep.cfg
    algorithm = str(cfg.algorithm)
    if prep.show:
        prep.log(
            f"Classical algorithm: {algorithm} ({backend_name()}) → "
            f"{prep.target_w}×{prep.target_h}"
        )
    if on_progress:
        on_progress({"type": "progress", "pct": 0.1, "message": f"Classical {algorithm}…"})
    check_cancel(cfg.cancel_event)
    # finalize unwraps the padding and fixes the exact size.
    tw, th = run_canvas_targets(prep)
    if algorithm != "vectorize_scale":
        return resize_with_algorithm(algorithm, prep.img, tw, th)

    from .algorithms.plugins.vectorize_scale import vectorize_scale_resize

    if max(prep.img.shape[:2]) > 512:
        msg = (
            "Vectorize & scale works best on logos / flat graphics — "
            "large photos may look posterized and take longer."
        )
    else:
        msg = (
            "Vectorize & scale often breaks small text and thin lines — "
            "for small images use a neural model."
        )
    if prep.show:
        prep.log(msg)
    if on_progress:
        on_progress({"type": "progress", "pct": 0.12, "message": msg})
    return vectorize_scale_resize(prep.img, tw, th, **cfg.vectorize.model_dump())


def resolve_tile(
    tile: str | int,
    device,
    half: bool,
    *,
    model_bytes: int | None = None,
) -> int:
    if tile == "auto" or tile is None:
        return auto_tile_size(device, half, model_bytes=model_bytes)
    try:
        return int(tile)
    except (TypeError, ValueError) as exc:
        raise click.UsageError(
            f"Invalid --tile value: {tile!r}. Use 'auto' or an integer."
        ) from exc


def denoise_amount(value: float | None) -> float | None:
    """``--denoise`` as used: None means off.

    0.5 used to be the "off" default. It stays off for this release, with a warning.
    """
    if value is None:
        return None
    if abs(value - 0.5) < 1e-6:
        warnings.warn(
            "--denoise 0.5 still means 'off' in this release; a later one will apply it. "
            "Leave the option out to turn denoise off.",
            stacklevel=3,
        )
        return None
    return float(np.clip(value, 0.0, 1.0))


def _apply_denoise_dni(
    descriptor, cfg: UpscaleConfig, model_name: str, device, half, log, show
) -> None:
    """Blend general / WDN weights when --denoise is set for the general pair.

    Endpoints: 0 → general, 1 → full WDN.
    """
    w_wdn = denoise_amount(cfg.denoise)
    if w_wdn is None:
        return
    general = "realesr-general-x4v3"
    wdn = "realesr-general-wdn-x4v3"
    if model_name not in (general, wdn):
        warnings.warn(
            f"--denoise is only applied for {general}/{wdn}; ignored for {model_name}.",
            stacklevel=2,
        )
        return
    blend_secondary_into(
        descriptor,
        other_name=wdn if model_name == general else general,
        # denoise=1 → full WDN into general; when already on WDN, blend toward general.
        alpha=(1.0 - w_wdn) if model_name == wdn else w_wdn,
        weights_dir=cfg.resolved_weights_dir(),
        device=device,
        half=half,
        ensure_model=ensure_model,
        load_model=load_model,
        log=log,
        show=show,
        label=f"Denoise DNI ({model_name})",
    )


class _ModelCache:
    """Keeps the last model loaded, so a batch does not load it again for every image."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._key: tuple | None = None
        self._value: Any = None

    def get(self, key: tuple, build: Callable[[], Any]) -> Any:
        if os.environ.get("UPSCALE_MODEL_CACHE", "1") == "0":
            return build()
        with self._lock:
            if self._key != key:
                self._drop()  # before loading: two models may not fit
                self._value = build()
                self._key = key
            return self._value

    def _drop(self) -> None:
        had = self._value is not None
        self._key = self._value = None
        if had:
            gc.collect()
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()

    def clear(self) -> None:
        with self._lock:
            self._drop()


_model_cache = _ModelCache()


def release_models() -> None:
    """Free the cached model (called when a server has been idle)."""
    _model_cache.clear()


@dataclass
class LoadedModel:
    """What a backend hands to the shared run: the model plus how to run it."""

    name: str
    label: str
    device: Any
    fp16: bool
    tile: int
    model_scale: int
    infer: Callable[[np.ndarray], np.ndarray] | None = None
    descriptor: Any = None
    sr_alpha: bool = False


def _file_stamp(path: Any) -> tuple:
    try:
        st = Path(path).stat()
        return str(path), st.st_mtime_ns, st.st_size
    except (OSError, TypeError):
        return (str(path),)


def _load_torch(
    cfg: UpscaleConfig, prep: PreparedJob, on_progress: Callable[[dict], None] | None
) -> LoadedModel:
    model_name = effective_model(cfg)
    if cfg.fast and prep.show:
        prep.log(f"Fast mode: using model {model_name}")
    dev = resolve_device(cfg.resolved_device_str())
    half = cfg.resolved_half()
    if half and getattr(dev, "type", None) == "cpu":
        warnings.warn("--half is ignored on CPU (fp16 not accelerated there).", stacklevel=2)
        half = False

    model_scale = registry_scale(model_name)
    descriptor = None
    half_refused = False
    if prep.scale > 1.0:
        check_cancel(cfg.cancel_event)
        if prep.show:
            prep.log("Loading model ...")
        if on_progress:
            on_progress({"type": "loading_model", "pct": 0.02, "message": "Loading model…"})
        weights_dir = cfg.resolved_weights_dir()
        model_path = ensure_model(model_name, weights_dir)
        check_cancel(cfg.cancel_event)

        def build() -> Any:
            loaded = load_model(model_path, dev, half)
            _apply_denoise_dni(loaded, cfg, model_name, dev, half, prep.log, prep.show)
            if cfg.blend_model and 0.0 < cfg.blend < 1.0:
                blend_secondary_into(
                    loaded,
                    other_name=cfg.blend_model,
                    alpha=float(cfg.blend),
                    weights_dir=weights_dir,
                    device=dev,
                    half=half,
                    ensure_model=ensure_model,
                    load_model=load_model,
                    log=prep.log,
                    show=prep.show,
                    label="Model blend",
                )
            return loaded

        key = (load_model, _file_stamp(model_path), str(dev), half, str(weights_dir),
               cfg.denoise, cfg.blend_model, cfg.blend if cfg.blend_model else None)
        descriptor = _model_cache.get(key, build)
        half_refused = half and not half_is_safe(descriptor)
        if half_refused:
            half = False
            if prep.show:
                prep.log(f"Half precision is off: {model_name} is not reliable with it.")
        check_cancel(cfg.cancel_event)
        model_scale = resolve_model_scale(descriptor, fallback=model_scale)

    # Auto-tile after load: cuda.mem_get_info free already excludes resident
    # weights. Pass _model_param_bytes only as a soft headroom hint (15% in
    # auto_tile_size) so large models leave room for activations.
    resident = _model_param_bytes(dev) if descriptor is not None else 0
    tile = resolve_tile(cfg.tile, dev, half, model_bytes=resident if resident > 0 else None)
    if half_refused:  # a GPU preset's tile size assumes half precision
        tile = min(tile, resolve_tile("auto", dev, False, model_bytes=resident if resident > 0 else None))
    if prep.show and getattr(dev, "type", None) == "cpu":
        from .presets import CPU_NOTE

        prep.log(f"Running on CPU. {CPU_NOTE}")
    infer = None
    if descriptor is not None:
        from .backends.torch_infer import make_infer_fn

        infer = make_infer_fn(descriptor, dev, half)
    return LoadedModel(
        name=model_name,
        label=f"Device: {dev}",
        device=dev,
        fp16=half,
        tile=tile,
        model_scale=model_scale,
        infer=infer,
        descriptor=descriptor,
        sr_alpha=True,
    )


def _checkpoint_tile(cfg: UpscaleConfig) -> int | None:
    """Tile size of the checkpoint to resume: 'auto' may pick another one today."""
    if not cfg.resume_from_checkpoint or cfg.job_dir is None or cfg.tile != "auto":
        return None
    from .checkpoint import list_checkpoints

    items = list_checkpoints(cfg.job_dir)
    try:
        return int(items[0]["tile"]) if items else None
    except (KeyError, TypeError, ValueError):
        return None


def _run_neural(
    cfg: UpscaleConfig,
    prep: PreparedJob,
    load: Callable[..., LoadedModel],
    progress_callback: Callable[[str, float], None] | None,
    on_progress: Callable[[dict], None] | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Load the model with ``load``, run all passes, and enlarge the alpha channel."""
    model = load(cfg, prep, on_progress)
    tile = _checkpoint_tile(cfg) or model.tile
    if prep.show and cfg.tile == "auto":
        prep.log(f"Auto tile size: {tile}")
    overlap = clamp_overlap(cfg.overlap, tile)
    if overlap != cfg.overlap and prep.show:
        prep.log(f"Overlap clamped to {overlap} (must be < tile/2).")
    log_pass_summary(
        prep, device_label=model.label, model_name=model.name, model_scale=model.model_scale
    )
    has_alpha = prep.alpha is not None and prep.original_mode in ("RGBA", "LA")
    result = run(
        **build_run_kwargs(
            prep=prep,
            cfg=cfg,
            tile=tile,
            overlap=overlap,
            model_scale=model.model_scale,
            model_key=model_key(cfg, model.name),
            device=model.device,
            fp16=model.fp16,
            descriptor=model.descriptor,
            infer_fn=model.infer,
            progress_callback=progress_callback,
            on_progress=on_progress,
        )
    )
    if not has_alpha or prep.scale == 1.0:
        return result, prep.alpha
    if cfg.sr_alpha and not model.sr_alpha:
        warnings.warn(
            "--sr-alpha is not supported on the ONNX backend; using Lanczos for alpha.",
            stacklevel=2,
        )
    elif cfg.sr_alpha and prep.show and model.descriptor is not None and prep.scale > 1.0:
        prep.log("Upscaling alpha via SR ...")
    # Target the padded canvas; finalize unwraps with the same margins as RGB.
    tw, th = run_canvas_targets(prep)
    assert prep.alpha is not None
    alpha = upsample_alpha(
        prep.alpha,
        scale=prep.scale,
        target_w=tw,
        target_h=th,
        sr_alpha=bool(cfg.sr_alpha),
        allow_sr=model.sr_alpha,
        descriptor=model.descriptor,
        device=model.device,
        fp16=model.fp16,
        tile=tile,
        overlap=overlap,
        show_progress=False,
        model_scale=model.model_scale,
        disk_intermediate_threshold=cfg.disk_intermediate_threshold,
        cancel_event=cfg.cancel_event,
        pause_event=cfg.pause_event,
    )
    return result, alpha


def run_job(
    cfg: UpscaleConfig,
    load: Callable[..., LoadedModel] | None,
    *,
    progress_callback: Callable[[str, float], None] | None = None,
    on_progress: Callable[[dict], None] | None = None,
    echo: Callable[[str], None] | None = None,
) -> Path:
    """Prepare → upscale → finish. ``load`` is the backend's loader; None = classical."""
    prep = prepare_job(cfg, on_progress=on_progress, echo=echo)
    alpha: np.ndarray | None
    try:
        if load is None:
            result, alpha = _run_classical(prep, on_progress), prep.alpha
            if progress_callback:
                progress_callback("done", 1.0)
        else:
            result, alpha = _run_neural(cfg, prep, load, progress_callback, on_progress)
    except JobCancelled:
        emit_cancelled(on_progress)
        raise
    path = finalize_result(prep, result, on_progress=on_progress, out_alpha=alpha)
    # The only "done" event: the file is written.
    if on_progress:
        on_progress({"type": "done", "pct": 1.0, "message": "done"})
    return path


def warm_model(cfg: UpscaleConfig) -> None:
    """Load the model into the cache, so a timed run measures only the work."""
    if cfg.algorithm or resolve_backend() == "onnx":
        return
    _load_torch(cfg, prepare_job(cfg, echo=lambda _m: None), None)


def execute(
    cfg: UpscaleConfig,
    *,
    progress_callback: Callable[[str, float], None] | None = None,
    on_progress: Callable[[dict], None] | None = None,
    echo: Callable[[str], None] | None = None,
) -> Path:
    """Run a single upscale from cfg.input → cfg.output. Returns path written."""
    load: Callable[..., LoadedModel] | None = _load_torch
    if cfg.algorithm:
        load = None
    elif resolve_backend() == "onnx":
        from .backends.onnx_rt import execute_onnx

        return execute_onnx(
            cfg, progress_callback=progress_callback, on_progress=on_progress, echo=echo
        )
    return run_job(
        cfg, load, progress_callback=progress_callback, on_progress=on_progress, echo=echo
    )

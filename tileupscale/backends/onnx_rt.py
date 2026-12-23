"""ONNX Runtime upscale path — no PyTorch at runtime."""

from __future__ import annotations

import os
import threading
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..config import UpscaleConfig
from ..models import DEFAULT_WEIGHTS_DIR, effective_model, registry_scale

# Pre-exported ONNX weights. SPAN is hosted on GitHub Releases for the slim desktop.
ONNX_RELEASE_BASE = (
    "https://github.com/wwylon/tileupscale/releases/download/v0.7.2"
)
SPAN_ONNX_URL = f"{ONNX_RELEASE_BASE}/4x-spanx4-ch48.onnx"
SPAN_ONNX_SHA256 = "02820961b58e8dbdce64d12865a91786ff5cbf80b5cd180937ac93a786742745"

ONNX_MODELS: dict[str, dict] = {
    "4x-spanx4-ch48": {
        "scale": 4,
        "filename": "4x-spanx4-ch48.onnx",
        "description": "SPAN 4x (ONNX). Preferred slim desktop model.",
        "sha256": SPAN_ONNX_SHA256,
        "url": SPAN_ONNX_URL,
    },
    "RealESRGAN_x4plus": {
        "scale": 4,
        "filename": "RealESRGAN_x4plus.onnx",
        "description": "RealESRGAN x4plus (ONNX).",
        "sha256": None,
        "url": None,
    },
    "RealESRGAN_x4plus_anime_6B": {
        "scale": 4,
        "filename": "RealESRGAN_x4plus_anime_6B.onnx",
        "description": "Anime 6B (ONNX).",
        "sha256": None,
        "url": None,
    },
    "realesr-general-x4v3": {
        "scale": 4,
        "filename": "realesr-general-x4v3.onnx",
        "description": "General x4v3 (ONNX).",
        "sha256": None,
        "url": None,
    },
    "realesr-general-wdn-x4v3": {
        "scale": 4,
        "filename": "realesr-general-wdn-x4v3.onnx",
        "description": "General WDN x4v3 (ONNX).",
        "sha256": None,
        "url": None,
    },
}

# Cache ORT sessions by (path, providers) for the process lifetime.
# DirectML (and some CUDA EP builds) require serialized session.run per session.
_ORT_SESSION_CACHE: dict[tuple[str, tuple[str, ...]], object] = {}
_ORT_SESSION_LOCKS: dict[tuple[str, tuple[str, ...]], threading.Lock] = {}
_ORT_CACHE_GUARD = threading.Lock()


def _weights_dir(cfg: UpscaleConfig | None = None) -> Path:
    env = os.environ.get("UPSCALE_MODELS_DIR")
    if env:
        return Path(env)
    if cfg and cfg.weights_dir:
        return Path(cfg.weights_dir)
    return DEFAULT_WEIGHTS_DIR


def onnx_path_for(name: str, weights_dir: Path) -> Path:
    meta = ONNX_MODELS.get(name)
    filename = meta["filename"] if meta else f"{name}.onnx"
    return Path(weights_dir) / filename


def ensure_onnx_model(name: str, weights_dir: Path | None = None) -> Path:
    """Return path to .onnx weights; download when url+sha256 are configured."""
    wdir = weights_dir or DEFAULT_WEIGHTS_DIR
    wdir = Path(wdir)
    wdir.mkdir(parents=True, exist_ok=True)
    path = onnx_path_for(name, wdir)
    meta = ONNX_MODELS.get(name, {})
    if path.is_file():
        expected = meta.get("sha256")
        if expected:
            from ..models import _sha256

            if _sha256(path) != expected:
                path.unlink(missing_ok=True)
            else:
                return path
        else:
            return path
    url = meta.get("url")
    sha = meta.get("sha256")
    if url and sha:
        from ..models import _download_with_retries, _sha256

        _download_with_retries(url, path)
        if _sha256(path) != sha:
            path.unlink(missing_ok=True)
            raise RuntimeError(f"ONNX hash mismatch for {name}")
        return path
    hint_url = SPAN_ONNX_URL if name == "4x-spanx4-ch48" else ONNX_RELEASE_BASE
    raise FileNotFoundError(
        f"ONNX model not found: {path}\n"
        "Desktop / ONNX first-run:\n"
        f"  1. Download {name}.onnx from {hint_url}\n"
        f"  2. Save it as {path}\n"
        "Or use Models → Download now (SPAN downloads automatically).\n"
        "Developers: py -3 scripts/export_onnx.py "
        f"{name} -o {path}"
    )


def _ort_session(model_path: Path):
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    # Prefer CUDA when present; else DirectML (Windows slim); else CPU.
    preferred = []
    for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"):
        if p in available:
            preferred.append(p)
    if not preferred:
        preferred = ["CPUExecutionProvider"]
    key = (str(model_path.resolve()), tuple(preferred))
    with _ORT_CACHE_GUARD:
        cached = _ORT_SESSION_CACHE.get(key)
        if cached is not None:
            return cached, preferred[0], _ORT_SESSION_LOCKS[key]
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(str(model_path), opts, providers=preferred)
        lock = threading.Lock()
        _ORT_SESSION_CACHE[key] = session
        _ORT_SESSION_LOCKS[key] = lock
        return session, preferred[0], lock


def make_onnx_infer_fn(
    session,
    input_name: str,
    *,
    run_lock: threading.Lock | None = None,
) -> Callable[[np.ndarray], np.ndarray]:
    from ..infer_util import (
        nchw_float_batch_to_hwc,
        nchw_float_to_hwc,
        patch_to_nchw_float,
        patches_to_nchw_float,
    )

    lock = run_lock if run_lock is not None else threading.Lock()

    def infer(patch: np.ndarray) -> np.ndarray:
        as_uint8 = not np.issubdtype(patch.dtype, np.floating)
        x = patch_to_nchw_float(patch)
        with lock:
            out = session.run(None, {input_name: x})[0]
        return nchw_float_to_hwc(out, as_uint8=as_uint8)

    def infer_batch(patches: list) -> list:
        if not patches:
            return []
        as_uint8 = not np.issubdtype(patches[0].dtype, np.floating)
        shapes = {p.shape[:2] for p in patches}
        if len(shapes) != 1:
            return [infer(p) for p in patches]
        x = patches_to_nchw_float(patches)
        with lock:
            out = session.run(None, {input_name: x})[0]
        return nchw_float_batch_to_hwc(out, as_uint8=as_uint8)

    infer.infer_batch = infer_batch  # type: ignore[attr-defined]
    return infer


def _auto_tile() -> int:
    """Tile size from free VRAM (CUDA provider) or free RAM."""
    avail = None
    try:
        import torch

        if torch.cuda.is_available():
            avail = int(torch.cuda.mem_get_info()[0] * 0.50)
    except Exception:  # noqa: BLE001
        pass
    if avail is None:
        try:
            import psutil

            avail = int(psutil.virtual_memory().available * 0.25)
        except Exception:  # noqa: BLE001
            avail = 512 * 1024 * 1024
    guess = int(max(128, min(512, (avail / 8000) ** 0.5)))
    return (guess // 64) * 64 or 256


def _denoise_model(cfg: UpscaleConfig, name: str, wdir: Path) -> str:
    """ONNX cannot blend weights; above 0.5 use the denoise twin when it is on disk."""
    from ..engine import denoise_amount

    amount = denoise_amount(cfg.denoise)
    if amount is None:
        return name
    wdn = "realesr-general-wdn-x4v3"
    if name in ("realesr-general-x4v3", wdn) and amount > 0.5:
        if name == wdn or onnx_path_for(wdn, wdir).is_file():
            return wdn
    warnings.warn(
        "--denoise blending is not supported on the ONNX backend; ignored.", stacklevel=2
    )
    return name


def load_onnx(cfg: UpscaleConfig, prep: Any, on_progress: Any = None) -> Any:
    """Open an ONNX Runtime session for the shared run in ``engine``."""
    from ..engine import LoadedModel

    wdir = _weights_dir(cfg)
    if cfg.blend_model:
        warnings.warn(
            "blend_model weight interpolation needs Torch; ignored on ONNX. "
            "Export a pre-blended ONNX or use the Torch backend.",
            stacklevel=2,
        )
    name = _denoise_model(cfg, effective_model(cfg), wdir)
    infer = None
    provider = "cpu"
    if prep.scale > 1.0:
        path = ensure_onnx_model(name, wdir)
        if prep.show:
            prep.log(f"ONNX model: {path.name}")
        session, provider, lock = _ort_session(path)
        infer = make_onnx_infer_fn(session, session.get_inputs()[0].name, run_lock=lock)
    return LoadedModel(
        name=name,
        label=f"Backend: onnx/{provider}",
        device=None,
        fp16=False,
        tile=_auto_tile() if cfg.tile in ("auto", None) else int(cfg.tile),
        model_scale=int(ONNX_MODELS.get(name, {}).get("scale") or registry_scale(name)),
        infer=infer,
    )


def execute_onnx(cfg: UpscaleConfig, **callbacks: Any) -> Path:
    """Run a job on ONNX Runtime (no PyTorch needed)."""
    from ..engine import run_job

    return run_job(cfg, load_onnx, **callbacks)

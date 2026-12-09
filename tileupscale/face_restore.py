"""Optional GFPGAN face restoration (opt-in via ``tileupscale[face]`` / ``--face-restore``)."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np

# Injected by tests; production uses GFPGAN via spandrel when available.
_FACE_RESTORER: Callable[[np.ndarray], np.ndarray] | None = None

GFPGAN_NAME = "GFPGANv1.4"
GFPGAN_META = {
    "url": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
    "sha256": "e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad",
    "scale": 1,
    "description": "GFPGAN v1.4 face restoration (optional post-filter).",
}


def register_face_restorer(fn: Callable[[np.ndarray], np.ndarray] | None) -> None:
    """Register (or clear) a face restorer callable used by filters."""
    global _FACE_RESTORER
    _FACE_RESTORER = fn


def face_restorer_available() -> bool:
    return _FACE_RESTORER is not None or _can_load_gfpgan()


def _can_load_gfpgan() -> bool:
    try:
        import spandrel  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def _default_gfpgan_restore(img: np.ndarray, *, weights_dir: Path | None = None) -> np.ndarray:
    """Run GFPGAN via spandrel; returns uint8 RGB same shape as input."""
    import torch

    from . import models as models_mod
    from .models import ensure_model, load_model, resolve_device

    # Ensure registry entry exists for download/hash.
    if GFPGAN_NAME not in models_mod.MODELS:
        models_mod.MODELS[GFPGAN_NAME] = dict(GFPGAN_META)

    device = resolve_device("auto")
    path = ensure_model(GFPGAN_NAME, weights_dir)
    descriptor = load_model(path, device, fp16=False)
    # Face restore models expect BGR/RGB float — use spandrel's call if present.
    rgb = np.ascontiguousarray(img[:, :, :3], dtype=np.uint8)
    t = torch.from_numpy(rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    t = t.to(device)
    with torch.inference_mode():
        if callable(descriptor):
            out = descriptor(t)
        else:
            out = descriptor.model(t)
        if isinstance(out, (tuple, list)):
            out = out[0]
        if hasattr(out, "sample"):
            out = out.sample
    out = out.detach().float().cpu().clamp(0, 1)
    if out.ndim == 4:
        out = out[0]
    arr = (out.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    if arr.shape[0] != rgb.shape[0] or arr.shape[1] != rgb.shape[1]:
        from PIL import Image

        arr = np.array(
            Image.fromarray(arr).resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
    return arr


def restore_faces(
    img: np.ndarray,
    strength: float,
    *,
    weights_dir: Path | None = None,
) -> np.ndarray:
    """Blend face restoration into ``img`` by ``strength`` (0 = identity)."""
    a = float(np.clip(strength, 0.0, 1.0))
    if a <= 0.0:
        return img
    if img.dtype != np.uint8:
        # Face restore operates on 8-bit display buffers.
        if np.issubdtype(img.dtype, np.floating):
            work = (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            info = np.iinfo(img.dtype)
            work = (img.astype(np.float32) / float(info.max) * 255.0).clip(0, 255).astype(np.uint8)
    else:
        work = img

    try:
        if _FACE_RESTORER is not None:
            restored = _FACE_RESTORER(work)
        elif _can_load_gfpgan():
            restored = _default_gfpgan_restore(work, weights_dir=weights_dir)
        else:
            warnings.warn(
                "face_restore > 0 but GFPGAN is unavailable; "
                'install tileupscale with torch/spandrel (pip install "tileupscale[face]").',
                stacklevel=2,
            )
            return img
    except Exception as exc:  # noqa: BLE001 — soft-fail so upscale still saves
        warnings.warn(f"face_restore skipped: {exc}", stacklevel=2)
        return img

    if restored.shape != work.shape:
        from PIL import Image

        restored = np.array(
            Image.fromarray(restored).resize(
                (work.shape[1], work.shape[0]), Image.Resampling.LANCZOS
            ),
            dtype=np.uint8,
        )
    blend = (
        work.astype(np.float32) * (1.0 - a) + restored.astype(np.float32) * a
    ).clip(0, 255).astype(np.uint8)
    if img.dtype != np.uint8 and np.issubdtype(img.dtype, np.floating):
        return blend.astype(np.float32) / 255.0
    return blend

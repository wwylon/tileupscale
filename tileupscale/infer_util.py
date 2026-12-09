"""Shared patch normalize / denormalize for Torch and ONNX infer wrappers."""

from __future__ import annotations

import numpy as np


def patch_to_nchw_float(patch: np.ndarray) -> np.ndarray:
    """HWC uint8 / uint16 / float01 → float32 NCHW in [0, 1]."""
    arr = np.asarray(patch)
    if np.issubdtype(arr.dtype, np.floating):
        t = np.clip(arr.astype(np.float32), 0.0, 1.0)
    elif arr.dtype == np.uint16 or (
        np.issubdtype(arr.dtype, np.integer) and np.iinfo(arr.dtype).max > 255
    ):
        mx = float(np.iinfo(arr.dtype).max)
        t = arr.astype(np.float32) / mx
    else:
        t = arr.astype(np.float32) / 255.0
    if t.ndim == 2:
        t = t[:, :, None]
    return np.transpose(t, (2, 0, 1))[None, ...]


def patches_to_nchw_float(patches: list[np.ndarray]) -> np.ndarray:
    """Stack HWC patches → float32 NCHW batch (B, C, H, W)."""
    if not patches:
        raise ValueError("empty patch batch")
    if len(patches) == 1:
        return patch_to_nchw_float(patches[0])
    return np.concatenate([patch_to_nchw_float(p) for p in patches], axis=0)


def nchw_float_to_hwc(out: np.ndarray, *, as_uint8: bool = True) -> np.ndarray:
    """float NCHW/CHW [0,1] → HWC uint8 or float01."""
    arr = np.asarray(out, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[0]
    arr = np.transpose(arr, (1, 2, 0))
    if as_uint8:
        return np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
    return np.clip(arr, 0.0, 1.0)


def nchw_float_batch_to_hwc(out: np.ndarray, *, as_uint8: bool = True) -> list[np.ndarray]:
    """float NCHW batch → list of HWC tiles."""
    arr = np.asarray(out, dtype=np.float32)
    if arr.ndim == 3:
        return [nchw_float_to_hwc(arr, as_uint8=as_uint8)]
    return [nchw_float_to_hwc(arr[i], as_uint8=as_uint8) for i in range(arr.shape[0])]


def nchw_float_to_uint8(out: np.ndarray) -> np.ndarray:
    """float NCHW or CHW in [0, 1] → uint8 HWC."""
    return nchw_float_to_hwc(out, as_uint8=True)

"""Difference metrics for QA (numpy-only)."""

from __future__ import annotations

import numpy as np


def diff_metrics(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """PSNR and mean abs error between two same-shape arrays."""
    if a.shape != b.shape:
        raise ValueError("shape mismatch")
    af = a.astype(np.float32)
    bf = b.astype(np.float32)
    mae = float(np.mean(np.abs(af - bf)))
    mse = float(np.mean((af - bf) ** 2))
    if mse <= 1e-12:
        psnr = 99.0
    else:
        psnr = float(10.0 * np.log10((255.0**2) / mse))
    return {"mae": mae, "mse": mse, "psnr": psnr}

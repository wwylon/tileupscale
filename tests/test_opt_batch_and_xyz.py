"""OPT-001 micro-batch + C-004 XYZ export."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tileupscale.dzi import export_xyz
from tileupscale.presets import GPU_PRESETS, resolve_gpu_preset
from tileupscale.tiling import tiled_upscale


def test_mps_preset_exists():
    p = resolve_gpu_preset("mps")
    assert p.device == "mps"
    assert p.tile == 512
    assert "mps" in GPU_PRESETS


def test_micro_batch_infer_batch_used():
    img = np.zeros((32, 64, 3), dtype=np.uint8)
    calls = {"batch": 0, "single": 0}

    def infer(patch):
        calls["single"] += 1
        return np.repeat(np.repeat(patch, 2, axis=0), 2, axis=1)

    def infer_batch(patches):
        calls["batch"] += 1
        return [infer(p) for p in patches]

    infer.infer_batch = infer_batch  # type: ignore[attr-defined]
    out = tiled_upscale(
        img,
        infer,
        model_scale=2,
        tile=16,
        overlap=0,
        show_progress=False,
        batch_size=4,
    )
    assert out.shape == (64, 128, 3)
    assert calls["batch"] >= 1


def test_export_xyz(tmp_path: Path):
    rgb = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
    out = tmp_path / "big.png"
    root = export_xyz(rgb, out, tile_size=128)
    assert root.is_dir()
    assert any(root.rglob("*.png"))

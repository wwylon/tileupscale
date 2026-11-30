from __future__ import annotations

from pathlib import Path

import numpy as np

from tileupscale.dzi import export_dzi


def test_export_dzi_writes_pyramid(tmp_path: Path):
    rgb = np.zeros((64, 96, 3), dtype=np.uint8)
    rgb[:, :] = (40, 80, 120)
    out = tmp_path / "big.png"
    out.write_bytes(b"")  # placeholder primary path
    dzi = export_dzi(rgb, out, tile_size=32, fmt="jpg")
    assert dzi.exists()
    assert "TileSize=\"32\"" in dzi.read_text(encoding="utf-8")
    files = tmp_path / "big_files"
    assert files.is_dir()
    # top level should exist
    levels = [p for p in files.iterdir() if p.is_dir()]
    assert levels
    tiles = list(files.rglob("*.jpg"))
    assert tiles

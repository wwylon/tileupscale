from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile

from tileupscale.io_utils import ImageMeta, resolve_output_bit_depth, save_image


def test_resolve_bit_depth_auto_follows_source():
    assert resolve_output_bit_depth(8, None) == 8
    assert resolve_output_bit_depth(16, None) == 16
    assert resolve_output_bit_depth("auto", ImageMeta(source_bit_depth=16)) == 16
    assert resolve_output_bit_depth("auto", ImageMeta(source_bit_depth=8)) == 8


def test_save_uint16_tiff(tmp_path: Path):
    rgb = np.full((8, 8, 3), 128, dtype=np.uint8)
    path = save_image(
        rgb,
        tmp_path / "out.png",
        "RGB",
        None,
        fmt="png",
        bit_depth=16,
    )
    assert path.suffix.lower() in (".tif", ".tiff")
    arr = tifffile.imread(str(path))
    assert arr.dtype == np.uint16
    assert arr.shape[:2] == (8, 8)

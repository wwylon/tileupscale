"""F-016: 16-bit sources stay float01 through load/save when bit_depth=16."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tileupscale.io_utils import (
    ImageMeta,
    _to_float01,
    load_rgba_with_meta,
    resolve_output_bit_depth,
    save_image,
)
from tileupscale.tiling import tiled_upscale


def test_to_float01_uint16_preserves_gradient():
    arr = np.linspace(0, 65535, 256, dtype=np.uint16).reshape(16, 16)
    rgb = np.stack([arr, arr, arr], axis=-1)
    f01, bits = _to_float01(rgb)
    assert bits == 16
    assert f01.dtype == np.float32
    assert abs(float(f01.min()) - 0.0) < 1e-5
    assert abs(float(f01.max()) - 1.0) < 1e-4


def test_tiled_upscale_float01_roundtrip():
    img = np.linspace(0, 1, 48 * 48 * 3, dtype=np.float32).reshape(48, 48, 3)

    def infer(patch):
        # 2x nearest in float space
        return np.repeat(np.repeat(patch, 2, axis=0), 2, axis=1)

    out = tiled_upscale(
        img, infer, model_scale=2, tile=16, overlap=4, show_progress=False
    )
    assert out.dtype == np.float32
    assert out.shape == (96, 96, 3)
    assert float(out.max()) <= 1.0 + 1e-5


def test_save_uint16_from_float01(tmp_path: Path):
    rgb = np.full((8, 8, 3), 0.5, dtype=np.float32)
    path = save_image(
        rgb,
        tmp_path / "out.png",
        "RGB",
        None,
        bit_depth=16,
        meta=ImageMeta(source_bit_depth=16),
    )
    assert path.suffix.lower() in (".tif", ".tiff")
    import tifffile

    arr = tifffile.imread(str(path))
    assert arr.dtype == np.uint16
    assert int(arr.mean()) == 32768 or abs(int(arr.mean()) - 32767) <= 1


def test_load_tif_prefer_float01(tmp_path: Path):
    import tifffile

    src = (np.arange(64, dtype=np.uint16).reshape(8, 8) * 1000).clip(0, 65535)
    rgb = np.stack([src, src, src], axis=-1)
    p = tmp_path / "src.tif"
    tifffile.imwrite(str(p), rgb)
    out, _a, _m, meta = load_rgba_with_meta(p, prefer_float01=True)
    assert meta.source_bit_depth == 16
    assert np.issubdtype(out.dtype, np.floating)
    assert resolve_output_bit_depth("auto", meta) == 16

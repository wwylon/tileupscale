"""16-bit path keeps alpha, precision, resume data and colour tags (F-028…F-034)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from tileupscale.algorithms import resize_with_algorithm
from tileupscale.alpha_policy import upsample_alpha_lanczos
from tileupscale.checkpoint import load_pass_complete, save_pass_complete
from tileupscale.config import UpscaleConfig
from tileupscale.engine import execute
from tileupscale.io_utils import lanczos_resize, load_rgba_with_meta
from tileupscale.pipeline import _is_oom
from tileupscale.schema import FilterSettings

# Not a usable profile, only the header field we read: colour space "RGB ".
ICC = b"\0" * 16 + b"RGB " + b"\0" * 108


def _gradient16(channels: int, h: int = 24, w: int = 32) -> np.ndarray:
    ramp = np.linspace(1000, 60000, h * w).reshape(h, w).astype(np.uint16)
    planes = [ramp] * 3
    if channels == 4:
        planes.append(np.full((h, w), 32768, dtype=np.uint16))
    return np.dstack(planes)


def _run(tmp_path: Path, source: np.ndarray, **kwargs) -> Path:
    src = tmp_path / "in.tif"
    tifffile.imwrite(src, source, iccprofile=ICC, resolution=(300, 300), resolutionunit="INCH")
    cfg = UpscaleConfig(
        input=src,
        output=tmp_path / "out.tif",
        scale=3.0,
        algorithm="bicubic",
        format="tiff",
        bit_depth=16,
        quiet=True,
        **kwargs,
    )
    return execute(cfg, echo=lambda _m: None)


def test_rgba16_keeps_alpha_precision_and_colour_tags(tmp_path: Path):
    out = _run(tmp_path, _gradient16(4))
    with tifffile.TiffFile(out) as tif:
        page = tif.pages[0]
        arr = page.asarray()
        assert page.tags[34675].value == ICC
        num, den = page.tags[282].value
        assert round(num / den) == 300
    assert arr.dtype == np.uint16 and arr.shape == (72, 96, 4)
    assert abs(int(np.median(arr[:, :, 3])) - 32768) < 200  # was 0 or 65535
    assert np.count_nonzero(arr[:, :, 0] % 257) > arr[:, :, 0].size // 2  # not 8-bit


def test_seamless_alone_keeps_16_bit(tmp_path: Path):
    out = _run(tmp_path, _gradient16(3), filters=FilterSettings(seamless=True))
    arr = tifffile.imread(out)
    assert np.count_nonzero(arr % 257) > arr.size // 2


@pytest.mark.parametrize("name", ["nearest", "lanczos3", "texture_residual"])
def test_algorithms_accept_float_input(name: str):
    img = np.full((8, 8, 3), 0.5, dtype=np.float32)
    out = resize_with_algorithm(name, img, 16, 16)
    assert np.issubdtype(out.dtype, np.floating)
    assert abs(float(out.mean()) - 0.5) < 0.05  # was black


def test_lanczos_resize_float_is_not_quantised():
    img = np.full((8, 8, 3), 0.1234567, dtype=np.float32)
    assert abs(float(lanczos_resize(img, 12, 12).mean()) - 0.1234567) < 1e-4


def test_float_alpha_stays_float():
    alpha = np.full((8, 8), 0.5, dtype=np.float32)
    out = upsample_alpha_lanczos(alpha, target_w=16, target_h=16)
    assert np.issubdtype(out.dtype, np.floating) and abs(float(out.mean()) - 0.5) < 0.01


def test_pass_complete_roundtrip_float(tmp_path: Path):
    arr = np.random.default_rng(0).random((16, 16, 3), dtype=np.float32)
    save_pass_complete(tmp_path, 1, arr)
    loaded = load_pass_complete(tmp_path, 1)
    assert loaded is not None and loaded.dtype == np.float32
    np.testing.assert_array_equal(np.asarray(loaded), arr)


def test_non_rgb_profile_is_not_carried(tmp_path: Path):
    from PIL import Image

    gray_icc = b"\0" * 16 + b"GRAY" + b"\0" * 108
    path = tmp_path / "g.png"
    Image.new("L", (8, 8), 128).save(path, icc_profile=gray_icc)
    assert load_rgba_with_meta(path)[3].icc_profile is None


@pytest.mark.parametrize(
    "message,expected",
    [
        ("CUDA out of memory", True),
        ("ran OOM", True),
        ("Failed to allocate memory for requested buffer of size 1", True),
        ("E_OUTOFMEMORY", True),
        ("No such file: C:/zoom/room.png", False),
    ],
)
def test_is_oom(message: str, expected: bool):
    assert _is_oom(RuntimeError(message)) is expected

"""Filters keep more than 8 bits on the 16-bit path (F-052)."""

import numpy as np
import pytest

from tileupscale.filters import apply_post_filters, apply_pre_filters
from tileupscale.schema import FilterSettings

POST = ["edge", "halo_reduce", "color_contrast", "grain"]
PRE = ["pre_denoise", "jpeg_clean", "deblur"]


def _run(name: str, img: np.ndarray, amount: float = 0.6) -> np.ndarray:
    fn = apply_post_filters if name in POST else apply_pre_filters
    return fn(img, FilterSettings(**{name: amount}))


@pytest.mark.parametrize("name", POST + PRE)
def test_smooth_16bit_ramp_is_not_banded(name):
    # 600 columns across only about 8 of the 255 levels.
    row = np.linspace(0.40, 0.43, 600, dtype=np.float32)
    img = np.repeat(np.repeat(row[None, :, None], 40, 0), 3, 2)
    before = img.copy()
    out = _run(name, img)
    assert out.dtype == np.float32
    assert len(np.unique(out[20, :, 0])) > 300
    np.testing.assert_array_equal(img, before)  # input untouched


@pytest.mark.parametrize("name", POST + PRE)
@pytest.mark.parametrize("shape", [(300, 70, 3), (5, 5, 3), (1, 9, 3)])
def test_float_filter_matches_8bit(name, shape):
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    base = 90 + 60 * np.sin(xx / 6)[..., None] + 40 * np.cos(yy / 9)[..., None]
    img = np.clip(base + rng.integers(-15, 15, shape), 0, 255).astype(np.uint8)
    want = _run(name, img).astype(np.float32)
    got = _run(name, img.astype(np.float32) / 255) * 255
    assert got.min() >= 0 and got.max() <= 255
    # Pillow approximates the Gaussian, rounds down between steps, and unsharp masking
    # has a hard threshold: single pixels differ more than the average.
    diff = np.abs(got - want)
    assert diff.mean() < 1.3
    assert diff.max() <= (5.5 if name == "deblur" else 3.0)
    if shape[0] > 5:  # the filter does something, and more than the two versions differ
        assert np.abs(want - img).mean() > 2 * diff.mean()

"""Banded image work gives the pixels of whole-image work, with little extra memory."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest
from PIL import Image, ImageEnhance, ImageFilter

from tileupscale import filters, pipeline
from tileupscale.job_prep import apply_strength
from tileupscale.rows import LanczosStream, lanczos_resize


@pytest.fixture
def photo() -> np.ndarray:
    return np.random.default_rng(1).integers(0, 256, (700, 90, 3), dtype=np.uint8)


def whole(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Whole-image Lanczos, width first (Pillow 13 would pick the order from the shape)."""
    lanczos = Image.Resampling.LANCZOS
    wide = Image.fromarray(img).resize((w, img.shape[0]), lanczos)
    return np.asarray(wide.resize((w, h), lanczos))


@pytest.mark.parametrize("size", [(200, 1500), (40, 300), (33, 611), (90, 701)])
def test_banded_lanczos_matches_pillow(photo, size):
    got, want = lanczos_resize(photo, *size), whole(photo, *size)
    assert got.shape == want.shape
    assert np.abs(got.astype(int) - want).max() <= 1


@pytest.mark.parametrize("size", [(33, 611), (45, 350), (120, 900)])
@pytest.mark.parametrize("chunk", [1, 37, 512])
def test_streamed_resize_matches(photo, size, chunk):
    stream = LanczosStream(90, 700, *size, 3, np.uint8)
    for y in range(0, 700, chunk):
        stream.write(photo[y : y + chunk])
    assert np.abs(stream.result.astype(int) - whole(photo, *size)).max() <= 1


def test_banded_filters_match_whole_image(photo):
    pil = Image.fromarray(photo)
    edge = Image.blend(pil, pil.filter(ImageFilter.EDGE_ENHANCE), 0.4)
    assert np.array_equal(filters._edge_enhance(photo, 0.4), np.asarray(edge))
    color = ImageEnhance.Color(ImageEnhance.Contrast(pil).enhance(1 + 0.35 * 0.5)).enhance(
        1 + 0.25 * 0.5
    )
    assert np.array_equal(filters._color_contrast(photo, 0.5), np.asarray(color))


def test_strength_blend_needs_no_float_copies():
    src = np.zeros((500, 500, 3), np.uint8)
    out = np.full((3000, 3000, 3), 200, np.uint8)
    tracemalloc.start()
    mixed = apply_strength(out, src, 3000, 3000, 0.5)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert int(mixed[0, 0, 0]) == 100
    assert peak < 2.5 * out.nbytes  # it was 13x


def _run(img, scale, infer, **kw):
    return pipeline.run(
        img, scale=scale, descriptor=None, device=None, fp16=False, tile=32, overlap=8,
        show_progress=False, model_scale=4, infer_fn=infer, **kw,
    )


def x4(p: np.ndarray) -> np.ndarray:
    return p.repeat(4, axis=0).repeat(4, axis=1)


def test_last_pass_is_never_held_at_full_size(photo, tmp_path):
    streamed = _run(photo, 1.5, x4)
    on_disk = _run(photo, 1.5, x4, job_dir=tmp_path)
    assert np.abs(streamed.astype(int) - on_disk).max() <= 1


def test_smaller_tile_after_oom_is_kept_for_the_next_pass(monkeypatch):
    seen = []

    def infer(patch):
        seen.append(max(patch.shape[:2]))
        if max(patch.shape[:2]) > 128:
            raise RuntimeError("CUDA out of memory")
        return x4(patch)

    img = np.zeros((200, 200, 3), np.uint8)
    with pytest.warns(UserWarning, match="OOM"):
        pipeline.run(
            img, scale=16, descriptor=None, device=None, fp16=False, tile=256, overlap=16,
            show_progress=False, model_scale=4, infer_fn=infer,
        )
    assert sum(s > 128 for s in seen) == 1


def test_draft_runs_one_pass(photo):
    sizes = []
    out = _run(photo[:60], 8, lambda p: (sizes.append(p.shape), x4(p))[1], draft=True)
    assert out.shape == (480, 720, 3)
    assert max(s[0] for s in sizes) <= 32 and len(sizes) == len(set(range(len(sizes))))
    full = []
    _run(photo[:60], 8, lambda p: (full.append(1), x4(p))[1])
    assert len(full) > 5 * len(sizes)


def test_transparent_tiles_skip_the_model():
    img = np.zeros((128, 128, 3), np.uint8)
    blank = np.ones((128, 128), bool)
    blank[:20, :20] = False
    calls = []
    out = _run(img, 4, lambda p: (calls.append(1), x4(p))[1], blank=blank)
    assert out.shape == (512, 512, 3)
    assert len(calls) == 1


def test_finished_pass_of_other_settings_is_not_reused(photo, tmp_path):
    img = photo[:40, :40]
    first = _run(img, 16, x4, job_dir=tmp_path, model_key="a")
    invert = lambda p: 255 - x4(p)  # noqa: E731
    again = _run(img, 16, invert, job_dir=tmp_path, model_key="b", resume_from_checkpoint=True)
    assert np.array_equal(again, first)  # inverted twice
    calls = []
    _run(img, 16, lambda p: (calls.append(1), x4(p))[1], job_dir=tmp_path, model_key="b",
         resume_from_checkpoint=True)
    assert not calls


@pytest.mark.parametrize("channels", [1, 2, 3, 4])
def test_16bit_png_keeps_its_depth(tmp_path, channels):
    import imagecodecs

    from tileupscale.io_utils import load_rgba_with_meta

    shape = (32, 40) if channels == 1 else (32, 40, channels)
    src = np.linspace(300, 65000, int(np.prod(shape))).astype(np.uint16).reshape(shape)
    path = tmp_path / "deep.png"
    path.write_bytes(imagecodecs.png_encode(src))
    want = src[..., None] if channels == 1 else src
    colour = want[..., :3] if channels > 2 else np.repeat(want[..., :1], 3, axis=2)

    rgb, alpha, _mode, meta = load_rgba_with_meta(path, prefer_float01=True)
    assert meta.source_bit_depth == 16
    assert np.abs(rgb - colour / 65535.0).max() < 1e-4
    assert (alpha is not None) == (channels in (2, 4))
    if alpha is not None:
        assert np.abs(alpha - want[..., -1] / 65535.0).max() < 1e-4

    rgb8 = load_rgba_with_meta(path)[0]
    assert rgb8.dtype == np.uint8
    assert np.abs(rgb8 - colour / 257.0).max() <= 1.0


@pytest.mark.parametrize("turn", range(1, 9))
def test_16bit_png_follows_exif_rotation(tmp_path, turn):
    """The 16-bit reader must turn the image exactly as Pillow does."""
    import imagecodecs
    from PIL import Image, ImageOps

    from tileupscale.io_utils import _read_16bit_png

    small = np.arange(6 * 9 * 3, dtype=np.uint8).reshape(6, 9, 3)
    path = tmp_path / "t.png"
    path.write_bytes(imagecodecs.png_encode(small.astype(np.uint16) * 257))
    img = Image.fromarray(small)
    img.getexif()[0x0112] = turn
    want = np.array(ImageOps.exif_transpose(img))
    got, _ = _read_16bit_png(path, turn)
    assert np.array_equal(got // 257, want)


def test_16bit_png_falls_back_to_pillow(tmp_path, monkeypatch):
    import imagecodecs

    from tileupscale import io_utils

    path = tmp_path / "deep.png"
    path.write_bytes(imagecodecs.png_encode(np.full((8, 9, 3), 30000, np.uint16)))

    def broken(*_a):
        raise ValueError("no decoder")

    monkeypatch.setattr(io_utils, "_read_16bit_png", broken)
    rgb = io_utils.load_rgba_with_meta(path)[0]
    assert rgb.shape == (8, 9, 3)
    assert abs(int(rgb[0, 0, 0]) - 30000 / 257) <= 1

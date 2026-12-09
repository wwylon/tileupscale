"""Shared helpers (C-014/C-015) and MCP input safety (F-037, F-038)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tileupscale.geometry import parse_crop
from tileupscale.io_utils import to_uint8
from tileupscale.mcp_server import batch_dest
from tileupscale.models import weights_path


def test_to_uint8_from_float_and_uint16():
    assert to_uint8(np.array([0.0, 0.5, 2.0], np.float32)).tolist() == [0, 128, 255]
    assert to_uint8(np.array([0, 65535], np.uint16)).tolist() == [0, 255]
    same = np.zeros(3, np.uint8)
    assert to_uint8(same) is same


def test_parse_crop():
    assert parse_crop("1, 2,3,4") == (1, 2, 3, 4)
    for bad in ("1,2,3", "a,b,c,d", "0,0,0,5", "-1,0,5,5"):
        with pytest.raises(ValueError):
            parse_crop(bad)


def test_batch_never_overwrites_source(tmp_path: Path):
    src = tmp_path / "a.png"
    assert batch_dest(src, tmp_path) != src
    assert batch_dest(src, tmp_path / "out") == tmp_path / "out" / "a.png"


def test_weights_path(tmp_path: Path):
    assert weights_path("m", {"url": "http://x/y.safetensors?d=1"}, tmp_path).name == "m.safetensors"
    assert weights_path("m", {}, tmp_path).name == "m.pth"
    assert weights_path("m", {"path": "C:/w/z.pt"}, tmp_path) == Path("C:/w/z.pt")


def test_tiled_blend_rounds_instead_of_darkening():
    from tileupscale.tiling import tiled_upscale

    img = np.full((40, 60, 3), 201, np.uint8)
    out = tiled_upscale(
        img, lambda p: np.repeat(np.repeat(p, 2, 0), 2, 1), 2, 32, 8, show_progress=False
    )
    assert (out == 201).all()

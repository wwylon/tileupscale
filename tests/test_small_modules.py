"""Modules that had no direct tests (C-017)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tileupscale.config import UpscaleConfig
from tileupscale.data_paths import DATA_ROOT
from tileupscale.infer_util import nchw_float_to_hwc, patch_to_nchw_float
from tileupscale.run_context import input_fingerprint
from tileupscale.system import gather_system_info
from tileupscale.weight_blend import blend_parameters


def test_blend_parameters_mixes_and_rejects_mismatch():
    a, b = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    with torch.no_grad():
        a.weight.fill_(0.0)
        b.weight.fill_(1.0)
    blend_parameters(a, b, 0.25)
    assert torch.allclose(a.weight, torch.full((2, 2), 0.25))
    before = a.weight.clone()
    with pytest.raises(ValueError):
        blend_parameters(a, torch.nn.Linear(3, 2), 0.5)
    assert torch.equal(a.weight, before)  # atomic: nothing changed


@pytest.mark.parametrize("dtype,top", [(np.uint8, 255), (np.uint16, 65535), (np.float32, 1)])
def test_patch_normalisation_round_trip(dtype, top):
    patch = np.full((4, 6, 3), top, dtype=dtype)
    nchw = patch_to_nchw_float(patch)
    assert nchw.shape == (1, 3, 4, 6) and float(nchw.max()) == 1.0
    assert (nchw_float_to_hwc(nchw) == 255).all()


def test_input_fingerprint(tmp_path: Path):
    path = tmp_path / "a.png"
    path.write_bytes(b"abc")
    assert input_fingerprint(UpscaleConfig(input=path)).startswith("a.png:3:")
    assert input_fingerprint(UpscaleConfig(input=tmp_path / "missing.png")) == ""


def test_data_root_has_ui_and_locales():
    assert (DATA_ROOT / "ui" / "index.html").is_file()
    assert (DATA_ROOT / "locales" / "en.json").is_file()


def test_system_info_cpu():
    info = gather_system_info(device="cpu")
    assert info.device == "cpu"

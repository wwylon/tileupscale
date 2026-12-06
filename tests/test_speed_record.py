"""CLI/MCP runs feed the speed calibration (F-020)."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from tileupscale import speed_stats
from tileupscale.config import UpscaleConfig


@pytest.fixture()
def stats_file(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "speed_stats.json"
    monkeypatch.setattr(speed_stats, "speed_stats_path", lambda: path)
    return path


def _cfg(tmp_path: Path, **kw) -> UpscaleConfig:
    src = tmp_path / "in.png"
    Image.new("RGB", (400, 300), (5, 5, 5)).save(src)
    return UpscaleConfig(input=src, output=tmp_path / "out.png", scale=4, device="cpu", cpu=True, **kw)


def test_record_cfg_run_stores_sample(stats_file, tmp_path):
    entry = speed_stats.record_cfg_run(_cfg(tmp_path), 12.0)
    assert entry is not None
    assert entry["key"].endswith("|cpu|h0")
    assert entry["mp_s"] == pytest.approx(0.12 / 12.0, rel=0.05)  # 400x300 input = 0.12 MP
    assert len(speed_stats.load_speed_stats()) == 1


def test_record_cfg_run_uses_crop_size(stats_file, tmp_path):
    entry = speed_stats.record_cfg_run(_cfg(tmp_path, crop=(0, 0, 100, 100)), 5.0)
    assert entry is not None
    assert entry["mp_s"] == pytest.approx(0.01 / 5.0, rel=0.05)


def test_record_cfg_run_never_raises(stats_file, tmp_path):
    assert speed_stats.record_cfg_run(UpscaleConfig(), 3.0) is None
    missing = UpscaleConfig(input=tmp_path / "nope.png", scale=4)
    assert speed_stats.record_cfg_run(missing, 3.0) is None
    assert speed_stats.load_speed_stats() == []


def test_recorded_speed_calibrates_estimate(stats_file, tmp_path):
    speed_stats.record_cfg_run(_cfg(tmp_path), 12.0)
    hit = speed_stats.lookup_measured_mp_s(
        model="RealESRGAN_x4plus", device="cpu", half=False, algorithm=None, work_mp=0.12
    )
    assert hit is not None and hit["n"] == 1

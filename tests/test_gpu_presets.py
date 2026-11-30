"""GPU memory presets: table shape, CLI --gpu folding, API exposure."""

from __future__ import annotations

import pytest

from tileupscale.presets import (
    GPU_PRESETS,
    gpu_tile_for,
    list_presets,
    recommend_gpu_preset,
    resolve_gpu_preset,
)


def test_presets_span_cpu_and_2_to_80_gb():
    assert "cpu" in GPU_PRESETS
    gbs = [p.vram_gb for p in GPU_PRESETS.values() if p.vram_gb is not None]
    assert min(gbs) == 2 and max(gbs) == 80
    assert gbs == sorted(gbs)


def test_tiles_grow_with_memory_and_stay_in_bounds():
    tiles = [p.tile for p in GPU_PRESETS.values() if p.vram_gb is not None]
    assert tiles == sorted(tiles)
    assert all(t % 64 == 0 and 128 <= t <= 2048 for t in tiles)
    assert gpu_tile_for(0.5) == 128  # tiny cards clamp instead of failing


def test_cpu_preset_disables_fp16():
    cpu = GPU_PRESETS["cpu"]
    assert cpu.device == "cpu" and cpu.half is False
    assert "CPU" in cpu.note or "cpu" in cpu.note.lower()


@pytest.mark.parametrize("raw", ["6gb", "6GB", "6", " 6 gb "])
def test_resolve_accepts_loose_spellings(raw):
    assert resolve_gpu_preset(raw).id == "6gb"


def test_resolve_unknown_lists_choices():
    with pytest.raises(KeyError, match="2gb"):
        resolve_gpu_preset("7gb")


@pytest.mark.parametrize(
    ("total_mb", "cuda", "expected"),
    [(None, False, "cpu"), (8192, False, "cpu"), (5940, True, "6gb"), (24564, True, "24gb"), (81920, True, "80gb"), (1024, True, "2gb")],
)
def test_recommend(total_mb, cuda, expected):
    assert recommend_gpu_preset(total_mb, cuda).id == expected


def test_list_presets_exposes_gpus():
    gpus = list_presets()["gpus"]
    assert [g["id"] for g in gpus] == list(GPU_PRESETS)
    assert set(gpus[0]["settings"]) == {"device", "tile", "half", "overlap"}


def _fold(**kw):
    from tileupscale.cli import _apply_gpu_preset

    base = {"tile": "auto", "device": "auto", "cpu": False, "half": False}
    base.update(kw)
    _apply_gpu_preset(base)
    return base


def test_cli_gpu_sets_tile_device_half():
    kw = _fold(gpu="8gb")
    assert kw["tile"] == GPU_PRESETS["8gb"].tile
    assert kw["device"] == "cuda" and kw["half"] is True
    assert "gpu" not in kw


def test_cli_explicit_tile_and_device_win():
    kw = _fold(gpu="8gb", tile="256", device="cpu")
    assert kw["tile"] == "256" and kw["device"] == "cpu" and kw["half"] is False


def test_cli_cpu_preset():
    kw = _fold(gpu="cpu")
    assert kw["cpu"] is True and kw["half"] is False and kw["tile"] == 256


def test_cli_bad_preset_is_usage_error():
    import click

    with pytest.raises(click.UsageError):
        _fold(gpu="nope")


def test_api_apply_gpu_kind():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from tileupscale.server import app

    r = TestClient(app).post("/api/presets/apply", json={"id": "4gb", "kind": "gpu"})
    assert r.status_code == 200
    assert r.json()["settings"]["tile"] == GPU_PRESETS["4gb"].tile
    assert TestClient(app).post("/api/presets/apply", json={"id": "x", "kind": "gpu"}).status_code == 404

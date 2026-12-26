"""Half precision: automatic only where it was measured to help, an explicit choice always wins."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from click.testing import CliRunner

from tileupscale import cli, engine
from tileupscale.config import UpscaleConfig
from tileupscale.config_resolver import resolve_job
from tileupscale.models import half_is_safe, use_half

RRDB, SPAN = "RealESRGAN_x4plus", "4x-spanx4-ch48"


@pytest.fixture
def card(monkeypatch):
    def fake(*names: str, current: int = 0) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: bool(names))
        monkeypatch.setattr(torch.cuda, "current_device", lambda: current)
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda i=0: names[int(i)])

    return fake


@pytest.mark.parametrize(
    ("name", "device", "model", "expected"),
    [
        ("NVIDIA GeForce RTX 4070", "auto", RRDB, True),
        ("NVIDIA GeForce RTX 4070", "cuda", RRDB, True),
        ("NVIDIA GeForce RTX 4070", "cpu", RRDB, False),
        ("NVIDIA GeForce RTX 4070", "auto", SPAN, False),
        ("NVIDIA GeForce GTX 1660 Ti", "auto", RRDB, False),
    ],
)
def test_automatic_choice(card, name, device, model, expected):
    card(name)
    assert use_half(None, device, model) is expected


def test_no_gpu_and_numbered_gpu(card):
    card()
    assert use_half(None, "auto", RRDB) is False
    card("NVIDIA GeForce GTX 1660", "NVIDIA RTX A6000")
    assert use_half(None, "cuda:0", RRDB) is False
    assert use_half(None, "cuda:1", RRDB) is True


def test_explicit_choice_wins(card):
    card("NVIDIA GeForce RTX 4070")
    assert use_half(False, "auto", RRDB) is False
    assert use_half(True, "auto", SPAN) is True


def test_job_settings(card):
    card("NVIDIA GeForce RTX 4070")
    assert resolve_job({"model": RRDB}).resolved_half() is True
    assert resolve_job({"model": RRDB, "half": False}).resolved_half() is False
    assert resolve_job({"model": RRDB, "fast": True}).resolved_half() is False
    assert UpscaleConfig(algorithm="lanczos3").resolved_half() is False
    assert UpscaleConfig(blend_model=SPAN).resolved_half() is False


def test_cli_offers_both_switches():
    out = CliRunner().invoke(cli.cli, ["upscale", "--help"]).output
    assert "--half / --no-half" in out


class _Weights(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 3, 1)


def _descriptor(arch: str, supports_half: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        architecture=SimpleNamespace(id=arch), supports_half=supports_half, model=_Weights(), scale=4
    )


def test_unsafe_models_are_recognised():
    assert half_is_safe(_descriptor("ESRGAN")) is True
    assert half_is_safe(_descriptor("SPAN")) is False  # wrong pixels on harsh patterns
    assert half_is_safe(_descriptor("HAT", supports_half=False)) is False


@pytest.mark.parametrize(("arch", "kept", "tile"), [("ESRGAN", True, 704), ("SPAN", False, 320)])
def test_gpu_preset_cannot_force_half_on_unsafe_model(monkeypatch, tmp_path, arch, kept, tile):
    monkeypatch.setattr(engine, "resolve_device", lambda _d: torch.device("cuda"))
    monkeypatch.setattr(engine, "ensure_model", lambda *_a: tmp_path / f"{arch}.pth")
    monkeypatch.setattr(engine, "load_model", lambda *_a: _descriptor(arch))
    monkeypatch.setattr(engine, "_model_param_bytes", lambda _d: 0)
    monkeypatch.setattr(engine, "auto_tile_size", lambda *_a, **_k: 320)
    seen = []
    prep = SimpleNamespace(scale=4.0, show=True, log=seen.append)
    cfg = UpscaleConfig(model=arch, device="cuda", half=True, tile=704)
    loaded = engine._load_torch(cfg, prep, None)
    assert loaded.fp16 is kept
    assert loaded.tile == tile
    assert any("Half precision is off" in m for m in seen) is not kept

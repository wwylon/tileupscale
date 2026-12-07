"""C-008: --json-events prints one JSON object per line."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner
from PIL import Image

from tileupscale import cli as cli_mod
from tileupscale.cli import cli


@pytest.fixture()
def png(tmp_path: Path) -> Path:
    p = tmp_path / "in.png"
    Image.new("RGB", (40, 30), (1, 2, 3)).save(p)
    return p


def _fake_ok(cfg, *, on_progress=None, **_kw):
    on_progress({"type": "loading_model", "pct": 0.02, "message": "Loading model…"})
    on_progress({"type": "tile", "pass": 1, "passes": 1, "pct": 0.5, "message": "tile 1/2"})
    Image.new("RGB", (160, 120)).save(cfg.output)
    return cfg.output


def _lines(output: str) -> list[dict]:
    return [json.loads(line) for line in output.splitlines() if line.strip()]


def test_json_events_success(png, tmp_path, monkeypatch):
    monkeypatch.setattr(cli_mod, "execute", _fake_ok)
    out = tmp_path / "out.png"
    res = CliRunner().invoke(cli, [str(png), str(out), "--scale", "4", "--cpu", "--json-events"])
    assert res.exit_code == 0, res.output
    events = _lines(res.output)  # every stdout line must be valid JSON
    assert [e["type"] for e in events] == ["started", "loading_model", "tile", "completed"]
    assert events[0]["input"] == str(png)
    assert events[-1]["output_size"] == [160, 120]
    assert events[-1]["seconds"] >= 0


def test_json_events_error_line_and_exit_code(png, tmp_path, monkeypatch):
    def boom(cfg, **_kw):
        raise RuntimeError("model missing")

    monkeypatch.setattr(cli_mod, "execute", boom)
    res = CliRunner().invoke(cli, [str(png), str(tmp_path / "o.png"), "--scale", "4", "--cpu", "--json-events"])
    assert res.exit_code == 1
    last = _lines(res.output)[-1]
    assert last["type"] == "error" and last["message"] == "model missing"


def test_json_events_rejects_dry_run(png, tmp_path):
    res = CliRunner().invoke(cli, [str(png), str(tmp_path / "o.png"), "--json-events", "--dry-run"])
    assert res.exit_code != 0
    assert "cannot be combined" in res.output


def test_json_events_keeps_stray_prints_off_stdout(png, tmp_path, monkeypatch):
    def noisy(cfg, *, on_progress=None, **_kw):
        print("Downloading RealESRGAN_x4plus ...")  # models.py prints like this
        print("  50%", end="", flush=True)
        Image.new("RGB", (8, 8)).save(cfg.output)
        return cfg.output

    monkeypatch.setattr(cli_mod, "execute", noisy)
    res = CliRunner().invoke(
        cli, [str(png), str(tmp_path / "o.png"), "--scale", "4", "--cpu", "--json-events"]
    )
    assert res.exit_code == 0, res.stderr
    assert [e["type"] for e in _lines(res.stdout)] == ["started", "completed"]
    assert "Downloading" in res.stderr

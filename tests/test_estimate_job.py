"""C-007 dry-run estimate (CLI + MCP) and C-009 --print-size."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from click.testing import CliRunner
from PIL import Image

from tileupscale.cli import cli
from tileupscale.estimate_job import estimate_job
from tileupscale.estimates import parse_print_size, target_size_for_print


@pytest.fixture()
def png(tmp_path: Path) -> Path:
    p = tmp_path / "in.png"
    Image.new("RGB", (200, 100), (10, 80, 160)).save(p)
    return p


def test_parse_print_size_units():
    assert parse_print_size("60x90cm", 300) == (7087, 10630)
    assert parse_print_size("8.5x11in", 300) == (2550, 3300)
    assert parse_print_size("200x300mm", 254) == (2000, 3000)
    assert parse_print_size("10×20CM", 300) == (1181, 2362)


@pytest.mark.parametrize("bad", ["60x90", "cm", "0x10cm", "axbcm", ""])
def test_parse_print_size_rejects(bad):
    with pytest.raises(ValueError):
        parse_print_size(bad, 300)


def test_target_size_fits_and_rotates_box():
    box = parse_print_size("60x90cm", 300)  # portrait box
    assert target_size_for_print(2000, 3000, *box) == 10630  # portrait image fills it
    assert target_size_for_print(3000, 2000, *box) == 10630  # landscape: box rotates
    assert target_size_for_print(1000, 1000, *box) == 7087  # square: limited by short side


def test_estimate_job_report(png):
    r = estimate_job(png, scale=4)
    assert r["input_size"] == [200, 100]
    assert r["output_size"] == [800, 400]
    assert r["passes"] == 1
    assert r["seconds_low"] <= r["seconds_high"]
    assert isinstance(r["checks"], list) and "ok" in r


def test_estimate_job_rejects_bad_scale(png):
    with pytest.raises(ValueError):
        estimate_job(png, scale=-1)


def test_cli_dry_run_json_writes_nothing(png, tmp_path):
    out = tmp_path / "out.png"
    res = CliRunner().invoke(cli, [str(png), str(out), "--scale", "2", "--dry-run", "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["output_size"] == [400, 200]
    assert not out.exists()


def test_cli_dry_run_defaults_to_4x_and_prints_text(png, tmp_path):
    res = CliRunner().invoke(cli, [str(png), str(tmp_path / "o.png"), "--dry-run"])
    assert res.exit_code == 0, res.output
    assert "800x400" in res.output


def test_cli_json_requires_dry_run(png, tmp_path):
    res = CliRunner().invoke(cli, [str(png), str(tmp_path / "o.png"), "--json"])
    assert res.exit_code != 0


def test_cli_print_size_sets_output_size(png, tmp_path):
    res = CliRunner().invoke(
        cli, [str(png), str(tmp_path / "o.png"), "--print-size", "10x5cm", "--dpi", "300", "--dry-run", "--json"]
    )
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["output_size"] == [1181, 590]  # aspect of the 2:1 image is kept


def test_cli_print_size_conflicts_with_scale(png, tmp_path):
    res = CliRunner().invoke(
        cli, [str(png), str(tmp_path / "o.png"), "--print-size", "10x5cm", "--scale", "2", "--dry-run"]
    )
    assert res.exit_code != 0
    assert "not both" in res.output


def test_cli_print_size_bad_value(png, tmp_path):
    res = CliRunner().invoke(cli, [str(png), str(tmp_path / "o.png"), "--print-size", "big", "--dry-run"])
    assert res.exit_code != 0


def test_mcp_estimate_tool(png):
    pytest.importorskip("mcp")
    from mcp.server.fastmcp import FastMCP  # noqa: F401  (fail loudly if mcp dropped it)

    from tileupscale.mcp_server import build_mcp, mcp_tool_catalog

    mcp = build_mcp()
    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert "estimate_upscale" in names
    out = asyncio.run(mcp.call_tool("estimate_upscale", {"input_path": str(png), "print_size": "10x5cm"}))
    text = json.dumps(out, default=lambda o: getattr(o, "text", str(o)))
    assert "1181" in text
    assert "estimate_upscale" in mcp_tool_catalog()["tools"]

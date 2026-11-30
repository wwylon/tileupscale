"""C-001 Step 2: CLI / server / MCP resolve to the same UpscaleConfig fields."""

from __future__ import annotations

from pathlib import Path

from tileupscale.config_resolver import resolve_job
from tileupscale.schema import FilterSettings, JobSettings

KEY_FIELDS = (
    "scale",
    "model",
    "tile",
    "overlap",
    "device",
    "half",
    "fast",
    "sr_alpha",
    "format",
    "quality",
)


def _snap(cfg) -> dict:
    return {k: getattr(cfg, k) for k in KEY_FIELDS}


def test_jobsettings_fields_snapshot():
    names = set(JobSettings.model_fields)
    for required in (
        "scale",
        "model",
        "tile",
        "device",
        "filters",
        "format",
        "overlap",
    ):
        assert required in names


def test_resolve_job_parity_cli_server_mcp(tmp_path: Path):
    js = JobSettings(
        scale=4.0,
        model="4x-spanx4-ch48",
        tile=256,
        overlap=16,
        device="cpu",
        half=False,
        fast=True,
        filters=FilterSettings(seamless=True),
        quiet=True,
    )
    inp = tmp_path / "in.png"
    out = tmp_path / "out.png"
    job_dir = tmp_path / "job"

    via_settings = resolve_job(
        js,
        input=inp,
        output=out,
        quiet=True,
        job_dir=job_dir,
        allow_client_weights_dir=False,
    )
    via_dict = resolve_job(
        js.model_dump(mode="python"),
        input=inp,
        output=out,
        quiet=True,
        job_dir=job_dir,
        allow_client_weights_dir=False,
    )
    # MCP-shaped: same JobSettings payload
    via_mcp = resolve_job(
        {
            "scale": 4.0,
            "model": "4x-spanx4-ch48",
            "tile": 256,
            "overlap": 16,
            "device": "cpu",
            "half": False,
            "fast": True,
            "filters": {"seamless": True},
            "quiet": True,
        },
        input=inp,
        output=out,
        quiet=True,
        cpu=True,
    )
    assert _snap(via_settings) == _snap(via_dict)
    assert _snap(via_settings) == _snap(via_mcp)
    assert via_settings.cpu is True
    assert via_settings.filters.seamless is True
    assert via_settings.weights_dir is None  # API-style disallow

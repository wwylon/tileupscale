"""Limits of the public Hugging Face demo (spaces/tileupscale/demo_rules.py)."""

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "spaces" / "tileupscale" / "demo_rules.py"
_spec = importlib.util.spec_from_file_location("demo_rules", _PATH)
rules = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rules)

JOB = "/api/jobs/" + "a" * 32


@pytest.mark.parametrize(
    "method,path",
    [
        ("POST", "/api/models"),
        ("POST", "/api/models/upload"),
        ("POST", "/api/models/x/download"),
        ("POST", "/api/compare"),
        ("POST", "/api/zip"),
        ("POST", "/api/benchmark"),
        ("POST", JOB + "/pause"),
        ("POST", JOB + "/resume-checkpoint"),
        ("GET", "/mcp"),
    ],
)
def test_unsafe_routes_are_denied(method, path):
    assert not rules.allowed(method, path)


def test_single_job_routes_are_allowed():
    assert rules.allowed("POST", "/api/jobs")
    assert rules.allowed("GET", JOB + "/result")


def test_settings_drop_paths_and_force_device():
    clean = rules.clean_settings(
        {"weights_dir": "/x", "job_dir": "/y", "name_pattern": {}, "device": "cpu"}
    )
    assert not {"weights_dir", "job_dir", "name_pattern"} & set(clean)
    assert clean["device"] == "auto"


@pytest.mark.parametrize(
    "raw",
    [
        {"model": "4x-UltraSharp"},
        {"algorithm": "vectorize_scale"},
        {"blend_model": "RealESRGAN_x4plus"},
        {"filters": {"face_restore": 0.5}},
        {"format": "psd"},
    ],
)
def test_choices_outside_the_demo_are_refused(raw):
    with pytest.raises(ValueError, match="online demo"):
        rules.clean_settings(raw)


def test_size_limits():
    rules.check_input(2048, 2048)
    rules.check_output(4, 8192, 4096)
    with pytest.raises(ValueError):
        rules.check_input(2049, 2048)
    with pytest.raises(ValueError):
        rules.check_output(4, 8193, 100)

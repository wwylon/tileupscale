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


@pytest.mark.parametrize("lang", rules.LANGUAGES)
def test_every_message_has_every_language(lang):
    values = dict(name="x", limit="4.2", width=1, height=2, edge=8192, scale=8)
    for key in rules._TEXT:
        assert rules.message(key, lang, **values)
    assert rules.blocked_reason("/api/zip", lang)


def test_refusal_is_translated():
    with pytest.raises(rules.Refused) as caught:
        rules.check_input(4000, 4000)
    assert "4000x4000" in caught.value.text("pl")
    assert caught.value.text("pl") != str(caught.value)
    assert rules.message("off", "xx") == rules.message("off", "en")


def test_stale_pending_expires_old_uploads():
    now = 10_000.0
    old = now - rules.PENDING_TTL_S - 1
    assert rules.stale_pending([("old", old), ("new", now)], now, 16) == ["old"]


def test_stale_pending_keeps_one_slot_free():
    now = 10_000.0
    pending = [(str(i), now - 100 + i) for i in range(16)]
    assert rules.stale_pending(pending, now, 16) == ["0"]


def test_cancel_flag(tmp_path):
    assert not rules.cancel_requested(tmp_path)
    (tmp_path / rules.CANCEL_FLAG).touch()
    assert rules.cancel_requested(tmp_path)

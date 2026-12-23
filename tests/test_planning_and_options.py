"""Estimates, model cache, workers and the options added after the December 2026 review."""

from __future__ import annotations

import io
import json
import os
import threading
import types
import zipfile

import numpy as np
import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient
from PIL import Image

from tileupscale import engine, server
from tileupscale.cli import cli
from tileupscale.config import UpscaleConfig
from tileupscale.estimate_job import estimate_config
from tileupscale.job_prep import plan_output
from tileupscale.worker import SerialWorker


def png(path, w=40, h=30, mode="RGB", **save):
    Image.new(mode, (w, h), 90).save(path, **save)
    return path


@pytest.fixture
def client():
    return TestClient(server.app)


def test_worker_survives_an_error_and_reports_idle():
    seen, idle = [], threading.Event()

    def run(item):
        seen.append(item)
        if item == 1:
            raise RuntimeError("bad item")

    w = SerialWorker(run, "t", on_idle=idle.set, idle_s=0.05)
    w.put(1)
    w.put(2)
    assert idle.wait(5)
    assert seen == [1, 2]


def test_dry_run_uses_crop_fast_and_format(tmp_path):
    src = png(tmp_path / "a.png", 400, 100)
    rep = estimate_config(UpscaleConfig(input=src, output=tmp_path / "o.png", scale=4, fast=True,
                                        crop=(0, 0, 100, 50)))
    assert rep["output_size"] == [400, 200]
    assert rep["model"] != "RealESRGAN_x4plus"
    big = estimate_config(UpscaleConfig(input=src, output=tmp_path / "o.webp", scale=50,
                                        format="webp", algorithm="lanczos3"))
    assert big["blocked"] and any(c["name"] == "Format" for c in big["checks"])


def test_estimate_writes_the_same_size_as_the_job(tmp_path):
    src = png(tmp_path / "a.png", 41, 30)
    cfg = UpscaleConfig(input=src, output=tmp_path / "o.png", scale=2.5, algorithm="bicubic",
                        quiet=True)
    planned, rep = plan_output(cfg), estimate_config(cfg)
    out = engine.execute(cfg)
    assert out == planned
    assert list(Image.open(out).size) == rep["output_size"]


def test_model_is_loaded_once_and_again_when_settings_change(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    loads = []

    def load(path, device, half):
        loads.append(path)
        net = torch.nn.Upsample(scale_factor=4)
        return types.SimpleNamespace(model=net.eval(), scale=4)

    monkeypatch.setattr(engine, "load_model", load)
    monkeypatch.setattr(engine, "ensure_model", lambda name, d: tmp_path / f"{name}.pth")
    monkeypatch.setattr(engine, "resolve_backend", lambda: "torch")
    src = png(tmp_path / "a.png")
    for i, model in enumerate(["RealESRGAN_x4plus"] * 2 + ["4x-UltraSharp"]):
        engine.execute(UpscaleConfig(input=src, output=tmp_path / f"{i}.png", scale=4, model=model,
                                     device="cpu", quiet=True, tile=64))
    assert len(loads) == 2
    engine.release_models()


def test_denoise_default_is_off_and_half_warns():
    assert engine.denoise_amount(None) is None
    assert engine.denoise_amount(0.7) == 0.7
    with pytest.warns(UserWarning, match="still means"):
        assert engine.denoise_amount(0.5) is None


def test_done_is_reported_once_after_the_file_exists(tmp_path):
    out = tmp_path / "o.png"
    seen = []
    engine.execute(
        UpscaleConfig(input=png(tmp_path / "a.png"), output=out, scale=2, algorithm="nearest",
                      quiet=True),
        on_progress=lambda e: seen.append(out.is_file()) if e["type"] == "done" else None,
    )
    assert seen == [True]


def test_keep_metadata_copies_exif_and_date(tmp_path):
    exif = Image.Exif()
    exif[0x010F] = "Maker"
    src = png(tmp_path / "a.jpg", exif=exif)
    os.utime(src, (1_500_000_000, 1_500_000_000))
    r = CliRunner().invoke(cli, [str(src), str(tmp_path / "o.png"), "-s", "2", "--algorithm",
                                 "nearest", "-q", "--keep-metadata"])
    assert r.exit_code == 0, r.output
    out = tmp_path / "o.png"
    assert Image.open(out).getexif()[0x010F] == "Maker"
    assert int(out.stat().st_mtime) == 1_500_000_000


def test_recursive_batch_keeps_folders(tmp_path):
    src = tmp_path / "in"
    (src / "sub").mkdir(parents=True)
    png(src / "a.png")
    png(src / "sub" / "b.png")
    args = ["batch", str(src), str(src / "out"), "-s", "2", "--algorithm", "nearest", "-q", "-r"]
    for _ in range(2):
        r = CliRunner().invoke(cli, [*args, "--on-exists", "skip"])
        assert r.exit_code == 0, r.output
    made = sorted(p.relative_to(src / "out").parts[:-1] for p in (src / "out").rglob("*.png"))
    assert made == [(), ("sub",)]


def test_resume_continues_and_cleans_up(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    src = png(tmp_path / "a.png", 64, 200)
    out = tmp_path / "o.png"
    calls = []

    def loader(limit):
        def infer(patch):
            calls.append(1)
            if limit and len(calls) > limit:
                raise RuntimeError("power cut")
            return patch.repeat(4, axis=0).repeat(4, axis=1)

        def load(cfg, prep, on_progress=None):
            return engine.LoadedModel("m", "d", None, False, 32, 4, infer=infer)

        return load

    monkeypatch.setattr(engine, "resolve_backend", lambda: "torch")
    args = [str(src), str(out), "-s", "4", "-q", "--resume", "--overlap", "8"]
    monkeypatch.setattr(engine, "_load_torch", loader(15))
    assert CliRunner().invoke(cli, args).exit_code != 0
    assert (tmp_path / ".o.png.tileupscale").is_dir()
    calls.clear()
    monkeypatch.setattr(engine, "_load_torch", loader(0))
    r = CliRunner().invoke(cli, args)
    assert r.exit_code == 0, r.output
    resumed = len(calls)
    assert not (tmp_path / ".o.png.tileupscale").exists()
    calls.clear()
    CliRunner().invoke(cli, [*args, "--on-exists", "overwrite"])
    assert resumed < len(calls)


def test_second_gpu_is_accepted_and_nonsense_is_not(tmp_path):
    from tileupscale.schema import JobSettings

    assert JobSettings(device="cuda:1").device == "cuda:1"
    with pytest.raises(ValueError):
        JobSettings(device="cuda:x")


def test_seam_quality_mode_is_gone(client):
    r = client.get("/api/jobs/" + "a" * 32 + "/quality", params={"mode": "seam"})
    assert r.status_code == 400


def test_compare_limits_and_run_ids(client, tmp_path):
    img = png(tmp_path / "a.png").read_bytes()
    body = json.dumps({"algorithms": ["nearest"] * 17, "crop": {"x": 0, "y": 0, "w": 8, "h": 8}})
    r = client.post("/api/compare", files={"file": ("a.png", img)}, data={"body": body})
    assert r.status_code == 400
    assert client.get("/api/compare/..%5C..%5Cx/status").status_code == 404


def test_paused_job_does_not_hang_the_benchmark_or_compare(client, tmp_path):
    from tileupscale.api import compare_routes as cr

    run = cr.CompareRun(id="0" * 32, dir=tmp_path)
    with server._execute_lock:
        t = threading.Thread(target=cr._compare_worker, args=(run, tmp_path, [], None, 2, "cpu", False))
        t.start()
        run.cancel_event.set()
        t.join(5)
    assert not t.is_alive() and run.state == "cancelled"


def test_zip_names_missing_results(client, _isolate_jobs_root):
    d = _isolate_jobs_root / "job1"
    d.mkdir()
    png(d / "result.png")
    r = client.post("/api/zip", json={"job_ids": ["job1", "gone"]})
    names = zipfile.ZipFile(io.BytesIO(r.content)).namelist()
    assert names == ["job1_result.png", "missing_results.txt"]
    assert not list(_isolate_jobs_root.glob("*.zip"))


def test_paths_are_hidden_on_public_hosts(monkeypatch, tmp_path):
    assert server.shown_path(tmp_path / "x.png") == str(tmp_path / "x.png")
    monkeypatch.setenv("UPSCALE_HIDE_PATHS", "1")
    assert server.shown_path(tmp_path / "x.png") == "x.png"


def test_expired_job_that_can_resume_keeps_its_folder(_isolate_jobs_root):
    kept = {}
    for name, strip in (("a", True), ("b", False)):
        d = _isolate_jobs_root / name
        (d / "checkpoints").mkdir(parents=True)
        if strip:
            (d / "checkpoints" / "strip.json").write_text("{}")
        job = server.JobRecord(id=name, job_dir=d, input_path=d, settings=server.JobSettings())
        job.state, job.finished_at = server.JobState.cancelled, 1.0
        server._jobs[name] = job
    server._purge_expired_jobs()
    kept = {p.name for p in _isolate_jobs_root.iterdir()}
    assert kept == {"a"} and not server._jobs


def test_web_job_reports_png_preview(tmp_path):
    prev = tmp_path / "display.png"
    src = tmp_path / "a.png"
    Image.fromarray(np.dstack([np.full((20, 20, 3), 7, np.uint8), np.full((20, 20), 60, np.uint8)])).save(src)
    engine.execute(UpscaleConfig(input=src, output=tmp_path / "o.png", scale=2, algorithm="nearest",
                                 quiet=True, preview_path=prev))
    assert Image.open(prev).mode == "RGBA" and Image.open(prev).size == (40, 40)


def test_output_may_not_silently_replace_the_input(tmp_path):
    from click.testing import CliRunner
    from PIL import Image

    from tileupscale.cli import main

    src = tmp_path / "a.png"
    Image.new("RGB", (20, 16), (9, 90, 200)).save(src)
    before = src.read_bytes()
    args = [str(src), str(src), "-s", "2", "--algorithm", "lanczos3"]

    result = CliRunner().invoke(main, args)
    assert result.exit_code != 0
    assert "same file" in result.output
    assert src.read_bytes() == before

    result = CliRunner().invoke(main, [*args, "--on-exists", "overwrite"])
    assert result.exit_code == 0, result.output
    assert Image.open(src).size == (40, 32)

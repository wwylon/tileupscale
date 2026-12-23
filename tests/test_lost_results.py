"""Finished work must not disappear, and one bad job must not block the queue (F-053..F-060)."""

from __future__ import annotations

import json
import time

import numpy as np
import pytest
from click.testing import CliRunner
from PIL import Image

from tileupscale import server
from tileupscale.checkpoint import StripCheckpoint, load_strip_checkpoint, save_strip_checkpoint
from tileupscale.cli import cli
from tileupscale.schema import JobSettings


@pytest.fixture
def jobs_root(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "JOBS_ROOT", tmp_path / "jobs")
    server._jobs.clear()
    yield tmp_path / "jobs"
    server._jobs.clear()


def _job(root, name, state=server.JobState.queued, **settings):
    d = root / name
    d.mkdir(parents=True)
    Image.new("RGB", (16, 12), (90, 120, 30)).save(d / "input.png")
    js = JobSettings(**{"scale": 2, "algorithm": "nearest", **settings})
    job = server.JobRecord(id=name, job_dir=d, input_path=d / "input.png", settings=js, state=state)
    server._jobs[name] = job
    return job


def _types(job):
    return [ev["type"] for _seq, ev in job.events.after(0, 0.1)]


def _photo(path, size=(20, 14), **kw):
    rng = np.random.default_rng(1)
    Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), np.uint8)).save(path, **kw)
    return path


# --- web jobs -------------------------------------------------------------


def test_long_job_survives_its_own_finish(jobs_root):
    job = _job(jobs_root, "long")
    job.created_at = time.time() - server.JOB_TTL_S - 100
    server._run_job("long")
    assert job.state == server.JobState.done
    assert "long" in server._jobs and job.output_path.is_file()


def test_finished_job_still_expires(jobs_root):
    job = _job(jobs_root, "old", server.JobState.done)
    job.created_at = job.finished_at = time.time() - server.JOB_TTL_S - 100
    server._purge_expired_jobs()
    assert "old" not in server._jobs and not job.job_dir.exists()


def test_batch_of_forty_keeps_every_result(jobs_root):
    jobs = [_job(jobs_root, f"b{i}", server.JobState.done) for i in range(40)]
    server._purge_expired_jobs()
    assert all(j.job_dir.is_dir() for j in jobs) and len(server._jobs) == 40


def test_setup_failure_ends_the_job_with_an_error_event(jobs_root, monkeypatch):
    job = _job(jobs_root, "bad")

    def boom(*_a, **_k):
        raise RuntimeError("setup broke")

    monkeypatch.setattr(server, "_settings_to_config", boom)
    server._run_job("bad")
    assert job.state == server.JobState.error and "setup broke" in job.error
    assert _types(job)[-1] == "error"


def test_finished_job_drops_work_files_but_keeps_result(jobs_root):
    job = _job(jobs_root, "work")
    (job.job_dir / "pass_1_out.uint8.mmap").write_bytes(b"x" * 100)
    (job.job_dir / "pass_1.png").write_bytes(b"preview")
    server._run_job("work")
    assert not list(job.job_dir.glob("pass_*_out.*"))
    assert (job.job_dir / "pass_1.png").is_file() and job.output_path.is_file()


def test_old_checkpoint_folders_expire(jobs_root):
    import os

    for name, age in (("fresh", 2 * 86400), ("ancient", 90 * 86400)):
        ck = jobs_root / name / "checkpoints"
        ck.mkdir(parents=True)
        (ck / "strip.json").write_text("{}")
        old = time.time() - age
        os.utime(jobs_root / name, (old, old))
    server._purge_stale_job_dirs_on_disk()
    assert (jobs_root / "fresh").is_dir() and not (jobs_root / "ancient").exists()


# --- strip checkpoints ----------------------------------------------------


def _meta(flush):
    return StripCheckpoint(
        pass_index=1, flush_row=flush, out_h=400, out_w=8, channels=3,
        model_scale=4, tile=64, overlap=16, config_hash="h",
    )


def _save(root, flush):
    save_strip_checkpoint(
        root, _meta(flush), carry_canvas=np.zeros((5, 8, 3), np.float32),
        carry_weight=np.ones((5, 8, 1), np.float32), carry_top=flush,
    )


def test_checkpoint_from_a_crash_between_its_two_files_is_refused(tmp_path):
    _save(tmp_path, 100)
    assert load_strip_checkpoint(tmp_path) is not None  # normal resume still loads
    old = (tmp_path / "checkpoints" / "strip.json").read_text()
    _save(tmp_path, 200)
    (tmp_path / "checkpoints" / "strip.json").write_text(old)
    assert json.loads(old)["flush_row"] == 100
    assert load_strip_checkpoint(tmp_path) is None


# --- batch and watch ------------------------------------------------------


@pytest.fixture
def folders(tmp_path):
    src, dst = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    _photo(src / "a.jpg")
    return src, dst


def _run(*args):
    return CliRunner().invoke(cli, [str(a) for a in args])


def test_batch_numbers_jpeg_sources_instead_of_overwriting(folders):
    src, dst = folders
    args = ("batch", src, dst, "--algorithm", "nearest", "--scale", 2, "-q")
    assert _run(*args).exit_code == 0
    first = next(dst.iterdir())
    first.write_bytes(b"edited by the user")
    assert _run(*args).exit_code == 0
    assert first.read_bytes() == b"edited by the user"
    assert len(list(dst.iterdir())) == 2


def test_batch_skip_leaves_existing_jpeg_result(folders):
    src, dst = folders
    args = ("batch", src, dst, "--algorithm", "nearest", "--scale", 2, "-q", "--on-exists", "skip")
    _run(*args)
    first = next(dst.iterdir())
    first.write_bytes(b"mine")
    r = _run(*args)
    assert "Skip a.jpg" in r.output and first.read_bytes() == b"mine"


def test_watch_target_size_does_not_repeat_or_retry(folders):
    src, dst = folders
    args = ("watch", src, dst, "--once", "--algorithm", "nearest", "--target-size", 40, "-q")
    assert _run(*args).exit_code == 0
    r = _run(*args)
    assert "Skip a.jpg" in r.output and "retry" not in r.output.lower()


def test_watch_refuses_the_same_folder(folders):
    src, _dst = folders
    r = _run("watch", src, src, "--once", "--algorithm", "nearest", "--scale", 2)
    assert r.exit_code != 0 and [p.name for p in src.iterdir()] == ["a.jpg"]


# --- saving ---------------------------------------------------------------


def test_failed_save_keeps_the_previous_file(tmp_path, monkeypatch):
    from tileupscale import io_utils

    out = tmp_path / "r.png"
    out.write_bytes(b"good old result")

    def broken(self, fp, *a, **k):
        with open(fp, "wb") as f:
            f.write(b"half")
        raise OSError("disk full")

    monkeypatch.setattr(Image.Image, "save", broken)
    with pytest.raises(OSError):
        io_utils.save_image(np.zeros((8, 8, 3), np.uint8), out, "RGB", None, "lzw")
    assert out.read_bytes() == b"good old result"
    assert not list(tmp_path.glob("*.part"))

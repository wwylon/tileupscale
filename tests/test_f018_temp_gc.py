"""F-018: orphan memmap / temp sweep."""

from __future__ import annotations

import time
from pathlib import Path

from tileupscale.temp_gc import sweep_orphan_temps


def test_sweep_removes_old_mmap(tmp_path: Path):
    jobs = tmp_path / "jobs"
    jobs.mkdir(exist_ok=True)
    orphan = jobs / "pass_1_out.uint8.mmap"
    orphan.write_bytes(b"\0" * 64)
    old = time.time() - 48 * 3600
    import os

    os.utime(orphan, (old, old))
    n = sweep_orphan_temps(older_than_s=24 * 3600, jobs_root=jobs, temp_root=tmp_path / "tmp")
    assert n >= 1
    assert not orphan.exists()


def test_sweep_keeps_checkpoint_mmap(tmp_path: Path):
    jobs = tmp_path / "job1"
    (jobs / "checkpoints").mkdir(parents=True)
    mmap = jobs / "pass_1_out.uint8.mmap"
    mmap.write_bytes(b"\0" * 32)
    ck = jobs / "checkpoints" / "strip.json"
    ck.write_text('{"flush_row": 1}', encoding="utf-8")
    sweep_orphan_temps(older_than_s=0, jobs_root=tmp_path, temp_root=tmp_path / "tmp")
    assert mmap.exists()


def test_sweep_does_not_walk_foreign_temp_dirs(tmp_path: Path):
    temp = tmp_path / "tmp"
    foreign = temp / "other-app"
    ours = temp / "upscale-jobs"
    for d in (foreign, ours):
        d.mkdir(parents=True)
        (d / "pass_1_out.uint8.mmap").write_bytes(b"\0")
    sweep_orphan_temps(older_than_s=-1, jobs_root=tmp_path / "none", temp_root=temp)
    assert (foreign / "pass_1_out.uint8.mmap").exists()
    assert not (ours / "pass_1_out.uint8.mmap").exists()

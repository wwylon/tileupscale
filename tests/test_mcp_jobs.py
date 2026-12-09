"""MCP background jobs: one worker, progress, cancel while queued and running."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

import pytest

from tileupscale import mcp_jobs
from tileupscale.mcp_jobs import JobStore
from tileupscale.tiling import JobCancelled


def _wait(store: JobStore, job_id: str, states: set[str], timeout: float = 5.0) -> dict:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        s = store.status(job_id)
        if s.get("state") in states:
            return s
        time.sleep(0.01)
    raise AssertionError(f"job stuck: {store.status(job_id)}")


def test_done_with_progress_and_output(tmp_path):
    store = JobStore()
    seen = []

    def run(job):
        job.update({"type": "progress", "pct": 0.5, "message": "pass 1/2"})
        seen.append(store.status(job.id)["pct"])
        return tmp_path / "out.png"

    job = store.submit(run, "a.png")
    s = _wait(store, job.id, {"done"})
    assert seen == [0.5]
    assert s["pct"] == 1.0 and s["output"].endswith("out.png")
    assert s["label"] == "a.png"


def test_error_is_reported():
    store = JobStore()

    def run(job):
        raise OSError("disk full")

    s = _wait(store, store.submit(run).id, {"error"})
    assert s["error"] == "disk full"


def test_cancel_running_job():
    store = JobStore()
    started = threading.Event()

    def run(job):
        started.set()
        while not job.cancel.is_set():
            time.sleep(0.01)
        raise JobCancelled()

    job = store.submit(run)
    assert started.wait(5)
    assert store.cancel(job.id) == "cancelling"
    assert _wait(store, job.id, {"cancelled"})["state"] == "cancelled"
    assert store.cancel(job.id) == "finished"


def test_jobs_run_one_at_a_time_and_queued_job_can_be_cancelled():
    store = JobStore()
    release = threading.Event()
    order: list[str] = []

    def slow(job):
        order.append("slow")
        release.wait(5)
        return Path("x")

    def quick(name):
        def run(job):
            order.append(name)
            return Path(name)

        return run

    first = store.submit(slow)
    second = store.submit(quick("second"))
    third = store.submit(quick("third"))
    _wait(store, first.id, {"running"})
    assert store.status(second.id)["state"] == "queued"
    assert store.status(third.id)["queued_ahead"] == 2
    assert store.cancel(second.id) == "cancelled"
    release.set()
    _wait(store, third.id, {"done"})
    assert order == ["slow", "third"]  # the cancelled job never ran


def test_unknown_id_and_trim():
    store = JobStore(keep=2)
    assert store.cancel("nope") == "not_found"
    assert store.status("nope")["status"] == "not_found"
    ids = [store.submit(lambda j: Path("x")).id for _ in range(5)]
    _wait(store, ids[-1], {"done"})
    time.sleep(0.05)
    assert len(store.list(50)) <= 3  # last finished record may be trimmed one step later


def test_blocking_tool_events_can_be_cancelled():
    store = JobStore()
    job_id, ev = store.track()
    assert store.cancel(job_id) == "cancelling" and ev.is_set()
    store.untrack(job_id)
    assert store.cancel(job_id) == "not_found"


def test_start_upscale_tool_runs_in_background(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    from tileupscale import engine, mcp_server

    src = tmp_path / "in.png"
    src.write_bytes(b"x")
    calls = {}

    def fake_execute(cfg, **kw):
        calls["cfg"] = cfg
        kw["on_progress"]({"pct": 0.4, "message": "pass 1/1"})
        return tmp_path / "out.png"

    monkeypatch.setattr(engine, "execute", fake_execute)
    monkeypatch.setattr(mcp_server, "_cfg", lambda *a, **k: object())
    monkeypatch.setattr("tileupscale.speed_stats.record_cfg_run", lambda *a, **k: None)
    mcp = mcp_server.build_mcp()
    res = asyncio.run(mcp.call_tool("start_upscale", {"input_path": str(src), "output_path": str(tmp_path / "out.png")}))
    text = str(res)
    assert "job_id" in text
    jobs = mcp_server.JOBS.list(5)
    s = _wait(mcp_server.JOBS, jobs[0]["job_id"], {"done"})
    assert s["output"].endswith("out.png")
    assert "cfg" in calls


def test_start_upscale_rejects_bad_input(tmp_path):
    pytest.importorskip("mcp")
    from tileupscale import mcp_server

    mcp = mcp_server.build_mcp()
    res = asyncio.run(mcp.call_tool("start_upscale", {"input_path": str(tmp_path / "none.png"), "output_path": "o.png"}))
    assert "No such image file" in str(res)
    res = asyncio.run(mcp.call_tool("start_upscale", {"input_path": "a", "output_path": "o", "scale": 2, "print_size": "10x10cm"}))
    assert "only one of" in str(res)


def test_module_states_are_strings():
    assert mcp_jobs.FINISHED == {"done", "error", "cancelled"}

"""Job state machine: pause while queued (F-026), duplicate queue entries (F-027)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tileupscale import server
from tileupscale.schema import JobSettings
from tileupscale.server import JobRecord, JobState


@pytest.fixture
def client() -> TestClient:
    return TestClient(server.app)


def _job(root, job_id: str = "a" * 32, **kwargs) -> JobRecord:
    job_dir = root / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    job = JobRecord(
        id=job_id,
        job_dir=job_dir,
        input_path=job_dir / "input.png",
        settings=JobSettings(scale=2, algorithm="nearest"),
        **kwargs,
    )
    server._jobs[job_id] = job
    return job


def test_resume_before_start_returns_to_queued(_isolate_jobs_root, client):
    job = _job(_isolate_jobs_root)
    assert client.post(f"/api/jobs/{job.id}/pause").status_code == 200
    assert client.post(f"/api/jobs/{job.id}/resume").status_code == 200
    assert job.state == JobState.queued


def test_cancel_paused_before_start(_isolate_jobs_root, client):
    job = _job(_isolate_jobs_root)
    client.post(f"/api/jobs/{job.id}/pause")
    assert client.post(f"/api/jobs/{job.id}/cancel").json()["status"] == "cancelled"
    assert job.state == JobState.cancelled


def test_worker_keeps_paused_state_and_can_resume(_isolate_jobs_root, client, monkeypatch):
    job = _job(_isolate_jobs_root)
    client.post(f"/api/jobs/{job.id}/pause")
    seen: list[JobState] = []

    def fake_sleep(_seconds):
        seen.append(job.state)
        assert client.post(f"/api/jobs/{job.id}/resume").status_code == 200

    monkeypatch.setattr("time.sleep", fake_sleep)
    monkeypatch.setattr(server, "execute", lambda *a, **k: (_ for _ in ()).throw(OSError("stop")))
    server._run_job(job.id)
    assert seen == [JobState.paused]
    assert job.state == JobState.error  # reached execute


@pytest.mark.parametrize("state", [JobState.done, JobState.cancelled, JobState.running])
def test_duplicate_queue_entry_is_ignored(_isolate_jobs_root, monkeypatch, state):
    job = _job(_isolate_jobs_root, state=state)
    monkeypatch.setattr(server, "execute", lambda *a, **k: pytest.fail("ran again"))
    server._run_job(job.id)
    assert job.state == state

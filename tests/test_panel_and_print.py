"""Job panel routes, print size and tile download."""

from __future__ import annotations

import io
import json
import time
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient
from PIL import Image

from tileupscale import server
from tileupscale.api import panel_routes
from tileupscale.cli import cli


@pytest.fixture
def client():
    return TestClient(server.app, client=("127.0.0.1", 5000))


def _png(size=(30, 20)) -> bytes:
    buf = io.BytesIO()
    pixels = np.random.default_rng(0).integers(0, 255, (size[1], size[0], 3), np.uint8)
    Image.fromarray(pixels).save(buf, "PNG")
    return buf.getvalue()


def _post(client, name="photo.png", **settings):
    body = {"algorithm": "nearest", **settings}
    return client.post(
        "/api/jobs",
        files={"file": (name, _png(), "image/png")},
        data={"settings": json.dumps(body)},
    )


def _done(client, **settings) -> str:
    reply = _post(client, **settings)
    assert reply.status_code == 200, reply.text
    jid = reply.json()["id"]
    deadline = time.time() + 20
    while time.time() < deadline:
        state = client.get(f"/api/jobs/{jid}").json()
        if state["state"] in ("done", "error"):
            assert state["state"] == "done", state
            return jid
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def _stop_worker(monkeypatch):
    """New jobs stay queued."""
    monkeypatch.setattr(server, "_job_queue", SimpleNamespace(put=lambda _id: None))


def _listed(client) -> dict:
    return {row["id"]: row for row in client.get("/api/jobs").json()["jobs"]}


def test_list_shows_name_size_and_space(client):
    jid = _done(client, name="Żółw zdjęcie.png", scale=2)
    data = client.get("/api/jobs").json()
    row = data["jobs"][0]
    assert (row["id"], row["name"], row["state"]) == (jid, "Żółw zdjęcie.png", "done")
    assert row["has_result"] and not row["has_tiles"] and not row["active"]
    assert 0 < row["bytes"] <= data["bytes"] and data["free_bytes"] > 0


def test_list_survives_a_server_restart(client):
    jid = _done(client, scale=2)
    server._jobs.clear()
    assert _listed(client)[jid]["state"] == "done"
    assert client.delete(f"/api/jobs/{jid}").status_code == 200
    assert jid not in _listed(client)


def test_running_jobs_come_first_with_time_left(client, monkeypatch):
    done = _done(client, scale=2)
    _stop_worker(monkeypatch)
    waiting = _post(client, scale=2).json()["id"]
    running = _post(client, scale=2).json()["id"]
    job = server._jobs[running]
    job.state, job.run_started_at, job.last_pct = server.JobState.running, time.time() - 10, 0.25
    rows = client.get("/api/jobs").json()["jobs"]
    assert [r["id"] for r in rows] == [running, waiting, done]
    assert rows[0]["seconds_left"] == pytest.approx(30, abs=2)
    assert rows[1]["seconds_left"] is None
    assert not rows[0]["cancelling"]
    client.post(f"/api/jobs/{running}/cancel")
    assert _listed(client)[running]["cancelling"]


def test_delete_removes_files_but_never_an_active_job(client, monkeypatch):
    jid = _done(client, scale=2)
    folder = server.JOBS_ROOT / jid
    assert folder.is_dir()
    assert client.delete(f"/api/jobs/{jid}").status_code == 200
    assert not folder.exists() and jid not in server._jobs
    assert client.delete(f"/api/jobs/{jid}").status_code == 404
    _stop_worker(monkeypatch)
    waiting = _post(client, scale=2).json()["id"]
    assert client.delete(f"/api/jobs/{waiting}").status_code == 409
    assert (server.JOBS_ROOT / waiting).is_dir()


def test_delete_refuses_folders_that_are_not_jobs(client):
    other = server.JOBS_ROOT / "keepme"
    other.mkdir(parents=True)
    (other / "a.txt").write_text("x")
    assert client.delete("/api/jobs/keepme").status_code == 404
    assert client.delete("/api/jobs/..%2F..").status_code in (400, 404, 405)
    assert (other / "a.txt").is_file()


def test_open_folder_only_for_this_computer(client, monkeypatch):
    opened = []
    monkeypatch.setattr(panel_routes, "_open_in_file_manager", opened.append)
    jid = _done(client, scale=2)
    url = f"/api/jobs/{jid}/open-folder"
    remote = TestClient(server.app, client=("192.168.1.7", 5000))
    assert remote.post(url).status_code == 403
    assert opened == []
    assert client.post(url).status_code == 200
    assert opened == [server.JOBS_ROOT / jid]
    monkeypatch.setenv("UPSCALE_HIDE_PATHS", "1")
    assert client.post(url).status_code == 403


@pytest.mark.parametrize(("kind", "wanted"), [("dzi", "result.dzi"), ("xyz", "result_xyz/0/0/0.png")])
def test_tiles_download(client, kind, wanted):
    jid = _done(client, scale=2, export_tiles=kind)
    assert _listed(client)[jid]["has_tiles"]
    reply = client.get(f"/api/jobs/{jid}/tiles")
    assert reply.status_code == 200
    assert "photo-tiles.zip" in reply.headers["content-disposition"]
    names = zipfile.ZipFile(io.BytesIO(reply.content)).namelist()
    assert wanted in names and len(names) >= 1
    assert not list(server.JOBS_ROOT.glob("upscale-zip-*"))


def test_tiles_missing(client):
    assert client.get(f"/api/jobs/{_done(client, scale=2)}/tiles").status_code == 404


# --- print size -----------------------------------------------------------


def test_web_print_size_fits_the_paper_and_tags_the_dpi(client):
    # 30x20 px on 10x15 cm at 100 dpi: turned to landscape, 591x394.
    jid = _done(client, print_size="10x15cm", print_dpi=100)
    with Image.open(io.BytesIO(client.get(f"/api/jobs/{jid}/result").content)) as im:
        assert im.size == (591, 394)
        assert im.info["dpi"][0] == pytest.approx(100, abs=0.1)


@pytest.mark.parametrize(
    "bad", [{"print_size": "big"}, {"print_size": "10x15cm", "scale": 2}, {"print_size": "900x900cm"}]
)
def test_bad_print_size_is_a_400(client, bad):
    assert _post(client, **bad).status_code == 400


def test_cli_print_size_tags_the_dpi(tmp_path):
    src = tmp_path / "a.png"
    src.write_bytes(_png())
    out = tmp_path / "b.png"
    args = [str(src), str(out), "--print-size", "10x15cm", "--dpi", "100", "--algorithm", "nearest"]
    done = CliRunner().invoke(cli, args)
    assert done.exit_code == 0, done.output
    with Image.open(out) as im:
        assert im.size == (591, 394) and im.info["dpi"][0] == pytest.approx(100, abs=0.1)

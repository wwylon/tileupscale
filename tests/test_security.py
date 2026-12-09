"""Local API guards: job-id escape (F-021), foreign Host/Origin (F-022)."""

from __future__ import annotations

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from tileupscale import server
from tileupscale.server import app


@pytest.fixture
def client() -> TestClient:
    return TestClient(app, base_url="http://127.0.0.1:8787")


@pytest.mark.parametrize("job_id", ["C:", "D:", "..", ".", "a/b", "a\\b", "x" * 65, ""])
def test_bad_job_id_rejected(job_id: str):
    with pytest.raises(HTTPException) as err:
        server._safe_job_dir(job_id)
    assert err.value.status_code == 400


def test_drive_letter_job_id_over_http(client: TestClient):
    assert client.get("/api/jobs/C:/result").status_code == 400


@pytest.mark.parametrize("host", ["evil.example", "evil.example:8787", "127.0.0.1.evil.example"])
def test_foreign_host_rejected(client: TestClient, host: str):
    assert client.get("/api/models", headers={"Host": host}).status_code == 403


@pytest.mark.parametrize("host", ["localhost:8787", "127.0.0.1", "[::1]:8787", "192.168.1.5:8787"])
def test_local_and_ip_hosts_allowed(client: TestClient, host: str):
    assert client.get("/api/models", headers={"Host": host}).status_code == 200


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "https://evil.example"},
        {"Origin": "null"},
        {"Origin": "http://127.0.0.1:9999"},
        {"Sec-Fetch-Site": "cross-site"},
    ],
)
def test_cross_site_post_rejected(client: TestClient, headers: dict[str, str]):
    r = client.post("/api/presets/apply", json={"id": "4gb", "kind": "gpu"}, headers=headers)
    assert r.status_code == 403


@pytest.mark.parametrize("headers", [{}, {"Origin": "http://127.0.0.1:8787"}])
def test_same_origin_and_non_browser_post_allowed(client: TestClient, headers: dict[str, str]):
    r = client.post("/api/presets/apply", json={"id": "4gb", "kind": "gpu"}, headers=headers)
    assert r.status_code == 200


def test_extra_allowed_host(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("UPSCALE_ALLOWED_HOSTS", "box.lan")
    assert client.get("/api/models", headers={"Host": "box.lan:8787"}).status_code == 200

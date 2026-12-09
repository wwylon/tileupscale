"""Upload size limits (F-023)."""

from __future__ import annotations

import asyncio
import io

import pytest
from fastapi import HTTPException, UploadFile
from fastapi.testclient import TestClient

from tileupscale import server
from tileupscale.api.uploads import read_upload


def test_read_upload_stops_at_limit():
    source = io.BytesIO(b"x" * (5 * 1024 * 1024))
    with pytest.raises(HTTPException) as err:
        asyncio.run(read_upload(UploadFile(source), 1024))
    assert err.value.status_code == 413
    assert source.tell() < 5 * 1024 * 1024  # did not read the whole file


def test_read_upload_returns_bytes():
    assert asyncio.run(read_upload(UploadFile(io.BytesIO(b"abc")), 3)) == b"abc"


def test_oversize_request_refused_before_parsing(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(server, "MAX_UPLOAD_BYTES", 10)
    r = TestClient(server.app).post(
        "/api/jobs", files={"file": ("a.png", b"x" * (3 * 1024 * 1024), "image/png")}
    )
    assert r.status_code == 413

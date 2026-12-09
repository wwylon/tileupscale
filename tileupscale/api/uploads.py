"""Bounded reading of uploaded files."""

from __future__ import annotations

from fastapi import HTTPException, UploadFile

_CHUNK = 1024 * 1024


async def read_upload(file: UploadFile, limit: int) -> bytes:
    """Return the upload's bytes, refusing with 413 as soon as ``limit`` is passed."""
    buf = bytearray()
    while chunk := await file.read(_CHUNK):
        buf += chunk
        if len(buf) > limit:
            raise HTTPException(413, f"Upload exceeds limit of {limit} bytes")
    return bytes(buf)

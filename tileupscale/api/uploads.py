"""Shared checks for uploaded images."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import HTTPException, UploadFile

from tileupscale.api import deps as D

_CHUNK = 1024 * 1024


async def read_upload(file: UploadFile, limit: int) -> bytes:
    """Return the upload's bytes, refusing with 413 as soon as ``limit`` is passed."""
    buf = bytearray()
    while chunk := await file.read(_CHUNK):
        buf += chunk
        if len(buf) > limit:
            raise HTTPException(413, f"Upload exceeds limit of {limit} bytes")
    return bytes(buf)


async def save_upload(file: UploadFile, folder: Path) -> Path:
    """Check type and size, then write ``folder/input.<ext>``. Raises 400 or 413.

    The caller creates and removes the folder. Writing runs off the event loop.
    """
    from tileupscale.io_utils import is_vector_input, require_raster_suffix

    try:
        suffix = require_raster_suffix(file.filename)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if is_vector_input(file.filename, file.content_type):
        raise HTTPException(
            400,
            "Vector images are not supported. "
            "Rasterize to PNG, TIFF, or another supported bitmap format first.",
        )
    content = await read_upload(file, D.MAX_UPLOAD_BYTES)
    path = folder / f"input{suffix}"
    await asyncio.to_thread(path.write_bytes, content)
    return path


def header_name(filename: str | None) -> str:
    """Base name that is safe in an HTTP header (Latin-1 only)."""
    return Path(filename or "image").name.encode("latin-1", "replace").decode("latin-1")

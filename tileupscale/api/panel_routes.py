"""Job panel: list jobs, delete finished ones, open a job's folder, download its tiles."""

from __future__ import annotations

import ipaddress
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from tileupscale.api import deps as D

router = APIRouter()

SOURCE_NAME = "source_name.txt"  # the uploaded file's own name, for the list
_sizes: dict[tuple[str, float], int] = {}  # (folder, mtime) -> bytes, finished jobs only


def _folder_bytes(folder: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(folder):
        for name in files:
            try:
                total += os.stat(os.path.join(root, name)).st_size
            except OSError:  # removed meanwhile
                pass
    return total


def _finished_bytes(folder: Path) -> int:
    """Size of a folder that no longer changes; tile folders hold thousands of files."""
    key = (folder.name, folder.stat().st_mtime)
    if key not in _sizes:
        if len(_sizes) > 5000:
            _sizes.clear()
        _sizes[key] = _folder_bytes(folder)
    return _sizes[key]


def _source_name(folder: Path) -> str:
    try:
        return (folder / SOURCE_NAME).read_text(encoding="utf-8").strip() or folder.name
    except OSError:
        found = next(iter(sorted(folder.glob("input.*"))), None)
        return found.name if found else folder.name


def _tiles(folder: Path) -> list[Path]:
    """What a tile export wrote: ``*.dzi`` with ``*_files``, or ``*_xyz``."""
    return [*folder.glob("*.dzi"), *folder.glob("*_files"), *folder.glob("*_xyz")]


def _seconds_left(job: Any) -> float | None:
    if job.state != D.JobState.running or job.last_pct < 0.02:
        return None  # too early to tell
    return round(D._active_run_seconds(job) * (1 - job.last_pct) / job.last_pct, 1)


def _row(folder: Path, state: str, *, active: bool, **more: Any) -> dict[str, Any]:
    result = None if active else D._find_result_file(folder)
    return {
        "id": folder.name,
        "name": _source_name(folder),
        "state": state,
        "active": active,
        "bytes": _folder_bytes(folder) if active else _finished_bytes(folder),
        "has_result": result is not None,
        "has_tiles": not active and bool(_tiles(folder)),
        **more,
    }


@router.get("/api/jobs")
def list_jobs() -> dict[str, Any]:
    """Every job with files on disk: active ones in running order, then newest first."""
    D._purge_expired_jobs()
    with D._jobs_lock:
        jobs = list(D._jobs.values())
    active_states = (D.JobState.queued, D.JobState.running, D.JobState.paused)
    active: list[dict[str, Any]] = []
    finished: list[dict[str, Any]] = []
    known = {job.id for job in jobs}
    for job in jobs:
        is_active = job.state in active_states
        try:
            row = _row(
                job.job_dir,
                job.state.value,
                active=is_active,
                pct=job.last_pct,
                error=job.error,
                time=job.finished_at or job.created_at,
                seconds_left=_seconds_left(job),
                # Set while the current tile is finished.
                cancelling=is_active and job.cancel_event.is_set(),
            )
        except OSError:
            continue  # folder deleted meanwhile
        (active if is_active else finished).append(row)
    if D.JOBS_ROOT.is_dir():
        for folder in D.JOBS_ROOT.iterdir():  # left by an earlier run of the server
            if folder.name in known or not (folder / "settings.json").is_file():
                continue
            try:
                done = D._find_result_file(folder) is not None
                row = _row(folder, "done" if done else "cancelled", active=False,
                           pct=1.0 if done else 0.0, error=None,
                           time=folder.stat().st_mtime, seconds_left=None)
            except OSError:
                continue
            finished.append(row)
    active.sort(key=lambda r: (r["state"] == "queued", r["time"]))
    finished.sort(key=lambda r: r["time"], reverse=True)
    rows = active + finished
    root = D.JOBS_ROOT if D.JOBS_ROOT.is_dir() else Path(tempfile.gettempdir())
    return {
        "jobs": rows,
        "bytes": sum(r["bytes"] for r in rows),
        "free_bytes": shutil.disk_usage(root).free,
        "keep_hours": round(D.JOB_TTL_S / 3600, 1),
        "now": time.time(),
    }


def _job_folder(job_id: str) -> Path:
    folder = D._safe_job_dir(job_id)
    if not folder.is_dir():
        raise HTTPException(404, "Job not found")
    return folder


@router.delete("/api/jobs/{job_id}")
def delete_job(job_id: str) -> dict[str, str]:
    """Delete a finished job with all its files. Active jobs must be cancelled first."""
    folder = _job_folder(job_id)
    if not (folder / "settings.json").is_file():
        raise HTTPException(404, "Job not found")  # not a job folder
    with D._jobs_lock:
        job = D._jobs.get(job_id)
        if job is not None:
            if job.state in (D.JobState.queued, D.JobState.running, D.JobState.paused):
                raise HTTPException(409, "Cancel the job before deleting it.")
            del D._jobs[job_id]
    shutil.rmtree(folder, ignore_errors=True)
    if folder.exists():
        raise HTTPException(409, "Some files are still in use. Try again in a moment.")
    return {"status": "deleted"}


def _is_local(request: Request) -> bool:
    try:
        return ipaddress.ip_address(request.client.host).is_loopback if request.client else False
    except ValueError:
        return False


def _open_in_file_manager(folder: Path) -> None:
    if sys.platform == "win32":
        os.startfile(folder)  # noqa: S606 - our own folder, checked by the caller
    else:
        opener = "open" if sys.platform == "darwin" else "xdg-open"
        subprocess.Popen([opener, str(folder)])


@router.post("/api/jobs/{job_id}/open-folder")
def open_folder(job_id: str, request: Request) -> dict[str, str]:
    """Show the job's folder in the file manager; only for a browser on this computer."""
    if not _is_local(request) or os.environ.get("UPSCALE_HIDE_PATHS") == "1":
        raise HTTPException(403, "Folders open only on the computer that runs tileupscale.")
    folder = _job_folder(job_id)
    try:
        _open_in_file_manager(folder)
    except OSError as exc:
        raise HTTPException(500, "Could not open the folder.") from exc
    return {"status": "opened"}


@router.get("/api/jobs/{job_id}/tiles")
def download_tiles(job_id: str) -> FileResponse:
    """The exported tile pyramid as a ZIP, built on disk."""
    folder = _job_folder(job_id)
    with D._jobs_lock:
        job = D._jobs.get(job_id)
    if job is not None and job.state != D.JobState.done:
        raise HTTPException(404, "Result not ready")
    parts = _tiles(folder)
    if not parts:
        raise HTTPException(404, "This job has no tiles.")
    fd, name = tempfile.mkstemp(prefix="upscale-zip-", suffix=".zip", dir=D.JOBS_ROOT)
    os.close(fd)
    target = Path(name)
    try:
        # Tiles are already compressed images.
        with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as zf:
            for part in parts:
                for path in [part] if part.is_file() else sorted(part.rglob("*")):
                    if path.is_file():
                        zf.write(path, path.relative_to(folder).as_posix())
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    return FileResponse(
        target,
        filename=f"{Path(_source_name(folder)).stem}-tiles.zip",
        background=BackgroundTask(target.unlink, missing_ok=True),
    )

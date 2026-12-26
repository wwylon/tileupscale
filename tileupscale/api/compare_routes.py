"""API routes split from server.py."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from tileupscale.api import deps as D
from tileupscale.api.uploads import save_upload
from tileupscale.tiling import JobCancelled

router = APIRouter()

class ZipBody(BaseModel):
    job_ids: list[str]


@router.post("/api/zip")
def api_zip(body: ZipBody) -> Response:
    """Zip completed job result files for batch download."""
    import zipfile

    if not body.job_ids:
        raise HTTPException(400, "job_ids required")
    if len(body.job_ids) > 64:
        raise HTTPException(400, "too many jobs")
    found: list[tuple[str, Path]] = []
    missing: list[str] = []
    for jid in body.job_ids:
        with D._jobs_lock:
            job = D._jobs.get(jid)
        result: Path | None = job.output_path if job is not None else None
        if result is None or not result.is_file():
            try:
                result = D._find_result_file(D._safe_job_dir(jid))
            except HTTPException:
                result = None
        if result is None:
            missing.append(jid)
        else:
            found.append((jid, result))
    if not found:
        raise HTTPException(404, "No completed results to zip")
    D.JOBS_ROOT.mkdir(parents=True, exist_ok=True)
    # Built on disk: a batch of large results does not fit in memory.
    fd, name = tempfile.mkstemp(prefix="upscale-zip-", suffix=".zip", dir=D.JOBS_ROOT)
    try:
        with os.fdopen(fd, "wb") as raw, zipfile.ZipFile(raw, "w", zipfile.ZIP_STORED) as zf:
            for jid, result in found:
                zf.write(result, arcname=f"{jid}_{result.name}")
            if missing:
                zf.writestr("missing_results.txt", "\n".join(missing) + "\n")
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
    return FileResponse(
        name,
        media_type="application/zip",
        filename="upscale-batch.zip",
        background=BackgroundTask(Path(name).unlink, missing_ok=True),
    )


# Limits: every variant is a full model run on the crop.
MAX_COMPARE_VARIANTS = 16
MAX_COMPARE_RUNS = 4


class CompareBody(BaseModel):
    models: list[str] = Field(default_factory=list)
    algorithms: list[str] = Field(default_factory=list)
    filters: list[str] = Field(default_factory=list)
    filter_amounts: dict[str, float] = Field(default_factory=dict)
    base_model: str = "RealESRGAN_x4plus"
    base_algorithm: str | None = None
    crop: dict[str, int]
    scale: float = Field(4.0, gt=0, le=16)
    device: str = "auto"
    half: bool | None = None


@dataclass
class CompareRun:
    id: str
    dir: Path
    cancel_event: threading.Event = field(default_factory=threading.Event)
    state: str = "running"  # running | done | cancelled | error
    results: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    message: str = ""
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None


def _compare_worker(
    run: CompareRun,
    input_path: Path,
    variants: list[dict[str, Any]],
    crop: Any,
    scale: float,
    device: str,
    half: bool | None,
) -> None:
    from tileupscale.compare import compare_variants
    from tileupscale.engine import release_models

    try:
        # Share the process-wide execute lock so compare never overlaps a job.
        # Another job may hold it for long (or be paused): stay cancellable.
        while not D._execute_lock.acquire(timeout=0.25):
            run.message = "waiting for the running job"
            if run.cancel_event.is_set():
                raise JobCancelled("cancelled")
        try:
            results = compare_variants(
                input_path,
                run.dir,
                variants=variants,
                crop=crop,
                scale=scale,
                device=device,
                half=half,
                cancel_event=run.cancel_event,
                progress=lambda msg, _frac: setattr(run, "message", msg),
            )
        finally:
            release_models()
            D._execute_lock.release()
        for row in results:
            if row.get("path"):
                row["path"] = D.shown_path(Path(row["path"]))
        run.results = results
        # Persist results for status after in-memory eviction
        try:
            (run.dir / "compare_results.json").write_text(
                json.dumps(results), encoding="utf-8"
            )
        except OSError:
            pass
        if run.cancel_event.is_set():
            run.state = "cancelled"
            run.message = "cancelled"
        else:
            run.state = "done"
            run.message = ""
    except JobCancelled:
        run.state = "cancelled"
        run.message = "cancelled"
    except Exception as exc:  # noqa: BLE001 — surface to status poller
        run.state = "error"
        run.error = str(exc)
        run.message = str(exc)
    finally:
        run.finished_at = time.time()


@router.post("/api/compare")
async def api_compare(
    file: UploadFile = File(...),
    body: str = Form("{}"),
) -> dict[str, Any]:
    """Start a crop compare; poll ``GET /api/compare/{id}/status`` until done."""
    from tileupscale.compare import build_variants
    from tileupscale.schema import CropRect

    try:
        raw = json.loads(body) if body.strip() else {}
        cb = CompareBody.model_validate(raw)
    except (json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(400, f"Invalid compare body: {exc}") from exc
    variants = build_variants(
        models=cb.models,
        algorithms=cb.algorithms,
        filters=cb.filters,
        filter_amounts=cb.filter_amounts,
        base_model=cb.base_model,
        base_algorithm=cb.base_algorithm,
    )
    if not variants:
        raise HTTPException(
            400, "Select at least one model, classical algorithm, or filter"
        )

    if len(variants) > MAX_COMPARE_VARIANTS:
        raise HTTPException(400, f"Compare at most {MAX_COMPARE_VARIANTS} variants at once")
    with D._compare_lock:
        if sum(r.state == "running" for r in D._compare_jobs.values()) >= MAX_COMPARE_RUNS:
            raise HTTPException(429, "Too many comparisons are running")

    run_id = uuid.uuid4().hex
    run_dir = D.JOBS_ROOT / f"compare-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        input_path = await save_upload(file, run_dir)
    except BaseException:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise
    crop = CropRect(
        x=int(cb.crop.get("x", 0)),
        y=int(cb.crop.get("y", 0)),
        w=int(cb.crop.get("w", 64)),
        h=int(cb.crop.get("h", 64)),
    )
    run = CompareRun(id=run_id, dir=run_dir, message="starting")
    with D._compare_lock:
        D._compare_jobs[run_id] = run
        D._compare_runs[run_id] = run_dir
    threading.Thread(
        target=_compare_worker,
        args=(run, input_path, variants, crop, cb.scale, cb.device, cb.half),
        name=f"compare-{run_id[:8]}",
        daemon=True,
    ).start()
    return {"id": run_id, "state": "running"}


def _run_folder(run_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", run_id):
        raise HTTPException(404, "Compare run not found")
    return D._compare_runs.get(run_id) or (D.JOBS_ROOT / f"compare-{run_id}")


@router.get("/api/compare/{run_id}/status")
def api_compare_status(run_id: str) -> dict[str, Any]:
    with D._compare_lock:
        run = D._compare_jobs.get(run_id)
    if run is None:
        run_dir = _run_folder(run_id)
        if not run_dir.is_dir():
            raise HTTPException(404, "Compare run not found")
        results: list[dict[str, Any]] = []
        meta = run_dir / "compare_results.json"
        if meta.is_file():
            try:
                results = json.loads(meta.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                results = []
        return {
            "id": run_id,
            "state": "done" if results else "error",
            "results": results,
            "message": "" if results else "Compare results unavailable after restart",
            "error": None if results else "results missing",
        }
    return {
        "id": run.id,
        "state": run.state,
        "results": run.results,
        "error": run.error,
        "message": run.message,
    }

@router.post("/api/compare/{run_id}/cancel")
def api_compare_cancel(run_id: str) -> dict[str, str]:
    with D._compare_lock:
        run = D._compare_jobs.get(run_id)
    if run is None:
        raise HTTPException(404, "Compare run not found")
    run.cancel_event.set()
    run.message = "cancelling"
    return {"status": "cancelling"}

@router.get("/api/compare/{run_id}/{model:path}")
def api_compare_result(run_id: str, model: str) -> FileResponse:
    run_dir = _run_folder(run_id)
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in model)
    path = run_dir / f"compare_{safe}.png"
    if not path.is_file():
        raise HTTPException(404, "Compare result not found")
    return FileResponse(path, media_type="image/png")

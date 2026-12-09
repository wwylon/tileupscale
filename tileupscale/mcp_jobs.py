"""Background jobs for the MCP server: one worker, records kept in memory.

A stdio MCP server lives as long as its client session, so nothing is written to
disk. One worker thread runs jobs one after another, which keeps VRAM to a single
job. Finished records are trimmed to the newest ``keep``.
"""

from __future__ import annotations

import itertools
import queue
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .tiling import JobCancelled

QUEUED, RUNNING, DONE, ERROR, CANCELLED = "queued", "running", "done", "error", "cancelled"
FINISHED = frozenset({DONE, ERROR, CANCELLED})


@dataclass
class McpJob:
    id: str
    label: str
    run: Callable[[McpJob], Path | None]
    cancel: threading.Event = field(default_factory=threading.Event)
    state: str = QUEUED
    pct: float = 0.0
    message: str = ""
    output: str | None = None
    error: str | None = None
    created: float = field(default_factory=time.monotonic)
    seq: int = 0  # submission order; clock ticks can tie on Windows
    started: float | None = None
    finished: float | None = None

    def update(self, event: dict[str, Any]) -> None:
        """``on_progress`` callback for ``engine.execute``."""
        pct = event.get("pct")
        if isinstance(pct, int | float):
            self.pct = max(self.pct, min(float(pct), 1.0))
        msg = event.get("message")
        if msg:
            self.message = str(msg)

    def eta_s(self) -> int | None:
        if self.state != RUNNING or self.started is None or self.pct < 0.05:
            return None
        elapsed = time.monotonic() - self.started
        return round(elapsed * (1.0 - self.pct) / self.pct)


class JobStore:
    def __init__(self, *, keep: int = 50) -> None:
        self._keep = keep
        self._lock = threading.Lock()
        self._jobs: dict[str, McpJob] = {}
        self._queue: queue.Queue[McpJob] = queue.Queue()
        self._seq = itertools.count(1)
        self._worker: threading.Thread | None = None
        # Cancel events of blocking tools (upscale_image, batch_upscale) that run on the caller.
        self._external: dict[str, threading.Event] = {}

    # -- blocking tools ---------------------------------------------------
    def track(self) -> tuple[str, threading.Event]:
        job_id, ev = uuid.uuid4().hex, threading.Event()
        with self._lock:
            self._external[job_id] = ev
        return job_id, ev

    def untrack(self, job_id: str) -> None:
        with self._lock:
            self._external.pop(job_id, None)

    # -- background jobs --------------------------------------------------
    def submit(self, run: Callable[[McpJob], Path | None], label: str = "") -> McpJob:
        job = McpJob(id=uuid.uuid4().hex, label=label, run=run)
        with self._lock:
            job.seq = next(self._seq)
            self._jobs[job.id] = job
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(
                    target=self._work, name="tileupscale-mcp-worker", daemon=True
                )
                self._worker.start()
        self._queue.put(job)
        return job

    def _work(self) -> None:
        while True:
            job = self._queue.get()
            if job.state == CANCELLED:  # cancelled while queued
                continue
            job.state = RUNNING
            job.started = time.monotonic()
            try:
                out = job.run(job)
                job.output = str(out) if out is not None else None
                job.pct = 1.0
                job.state = DONE
            except JobCancelled:
                job.state = CANCELLED
                job.message = "cancelled"
            except Exception as exc:  # noqa: BLE001
                job.state = ERROR
                job.error = str(exc) or type(exc).__name__
            finally:
                job.finished = time.monotonic()
                self._trim()

    def _trim(self) -> None:
        with self._lock:
            done = [j for j in self._jobs.values() if j.state in FINISHED]
            for j in sorted(done, key=lambda x: x.finished or 0)[: max(0, len(done) - self._keep)]:
                self._jobs.pop(j.id, None)

    def get(self, job_id: str) -> McpJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> str:
        """Return cancelling, cancelled, finished or not_found."""
        with self._lock:
            ev = self._external.get(job_id)
            job = self._jobs.get(job_id)
        if ev is not None:
            ev.set()
            return "cancelling"
        if job is None:
            return "not_found"
        if job.state in FINISHED:
            return "finished"
        job.cancel.set()
        if job.state == QUEUED:
            job.state = CANCELLED
            job.finished = time.monotonic()
            job.message = "cancelled before it started"
            return "cancelled"
        return "cancelling"

    def status(self, job_id: str) -> dict[str, Any]:
        job = self.get(job_id)
        if job is None:
            return {"status": "not_found", "job_id": job_id}
        return self._describe(job)

    def _describe(self, job: McpJob) -> dict[str, Any]:
        now = time.monotonic()
        d: dict[str, Any] = {
            "status": "ok",
            "job_id": job.id,
            "state": job.state,
            "pct": round(job.pct, 3),
            "message": job.message,
            "eta_s": job.eta_s(),
            "elapsed_s": round((job.finished or now) - job.started, 1) if job.started else 0.0,
            "label": job.label,
        }
        if job.state == QUEUED:
            with self._lock:
                ahead = sum(
                    1
                    for j in self._jobs.values()
                    if j.state in (QUEUED, RUNNING) and j.seq < job.seq
                )
            d["queued_ahead"] = ahead
        if job.output:
            d["output"] = job.output
        if job.error:
            d["error"] = job.error
        return d

    def list(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.seq, reverse=True)[:limit]
        return [self._describe(j) for j in jobs]

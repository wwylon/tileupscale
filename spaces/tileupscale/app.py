"""Hugging Face Space: the tileupscale web app, with demo limits (ZeroGPU).

The UI and most routes come from the installed ``tileupscale`` package. This file
adds what a public host needs:

* a default-deny list of API routes (no model add/upload, no other visitors' jobs),
* a settings and image-size check before a job is created,
* a GPU step called through the Gradio client (required for ZeroGPU quota).
"""

from __future__ import annotations

import io
import json
import os
import queue
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

# Must be set before tileupscale.server is imported.
os.environ.setdefault("UPSCALE_JOBS_DIR", str(Path(tempfile.gettempdir()) / "tileupscale-demo"))
os.environ.setdefault("UPSCALE_JOB_TTL_S", "1800")
os.environ.setdefault("UPSCALE_MAX_UPLOAD_BYTES", str(20 * 1024 * 1024))
os.environ.setdefault("UPSCALE_MAX_JOBS", "64")
os.environ.setdefault("UPSCALE_HIDE_PATHS", "1")

# ZeroGPU requires `spaces` to be imported before torch; absent when run locally.
try:
    import spaces
except ImportError:
    spaces = None

import demo_rules as rules
import gradio as gr
from fastapi import File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image

from tileupscale import server as S
from tileupscale.api import jobs as job_routes
from tileupscale.api.system_routes import api_locale as locale_route
from tileupscale.config import UpscaleConfig
from tileupscale.engine import execute
from tileupscale.estimates import parse_print_size, target_size_for_print
from tileupscale.job_prep import resolve_scale_and_targets
from tileupscale.models import DEFAULT_WEIGHTS_DIR, ensure_model
from tileupscale.system import gather_system_info

# Weights are fetched on startup, outside the GPU window.
for _name in rules.MODELS:
    ensure_model(_name, DEFAULT_WEIGHTS_DIR)

# Jobs are run by `run_job` below, never by the local background worker.
S._ensure_worker = lambda: None


class _Discard:
    def put(self, _item) -> None:
        pass


S._job_queue = _Discard()

# Open the advanced view unless the visitor chose the simple one.
S._prefer_view = lambda request: (
    "simple" if request.cookies.get("upscale_view") == "simple" else "advanced"
)

_running: set[str] = set()
_running_lock = threading.Lock()


def _gpu(fn):
    return spaces.GPU(duration=rules.GPU_SECONDS)(fn) if spaces else fn


@_gpu
def _execute_on_gpu(settings_json: str, input_path: str, output_path: str, job_dir: str):
    """Run one job and yield progress. Only plain values cross the process boundary."""
    settings = S.JobSettings.model_validate_json(settings_json)
    events: queue.Queue = queue.Queue()
    cancel = threading.Event()

    def work() -> None:
        try:
            cfg = S._settings_to_config(
                settings,
                input_path=Path(input_path),
                output_path=Path(output_path),
                job_dir=Path(job_dir),
                cancel_event=cancel,
                pause_event=threading.Event(),
            )
            out = execute(cfg, on_progress=events.put, echo=lambda _m: None)
            events.put({"type": "finished", "output": str(out), "cli": S.settings_to_cli(cfg)})
        except Exception as exc:  # noqa: BLE001
            events.put({"type": "failed", "message": str(exc)})

    threading.Thread(target=work, daemon=True).start()
    while True:
        if rules.cancel_requested(job_dir):
            cancel.set()  # the pipeline stops at the next tile
        try:
            event = events.get(timeout=0.5)
        except queue.Empty:
            continue
        kind = event.get("type")
        if kind in ("done", "error", "cancelled"):
            continue  # the parent reports these once the preview exists
        yield {k: v for k, v in event.items() if isinstance(v, str | int | float | bool | None)}
        if kind in ("finished", "failed"):
            return


def _finish(job, state, event: dict) -> None:
    job.state = state
    job.finished_at = time.time()
    S._push_event(job, event)


def _drop_stale_pending() -> None:
    """Cancel uploads nobody started, so they cannot lock the queue for everyone."""
    with S._jobs_lock, _running_lock:
        pending = [
            (jid, job.created_at)
            for jid, job in S._jobs.items()
            if job.state == S.JobState.queued and jid not in _running
        ]
        # Running jobs also count against MAX_QUEUE.
        capacity = S.MAX_QUEUE - len(_running)
        dropped = [S._jobs[jid] for jid in rules.stale_pending(pending, time.time(), capacity)]
        for job in dropped:
            job.state = S.JobState.cancelled
            job.finished_at = time.time()
    for job in dropped:  # outside the locks; tells a still-open page to stop waiting
        S._push_event(job, {"type": "cancelled", "message": "cancelled"})


def run_job(job_id: str) -> str:
    """Gradio endpoint the browser calls after creating a job."""
    job = S._get_job(job_id)
    with _running_lock:
        if job_id in _running or job.state != S.JobState.queued:
            return job.state.value
        _running.add(job_id)
    try:
        job.state = S.JobState.running
        output = job.job_dir / f"result{S._output_suffix(job.settings)}"
        steps = _execute_on_gpu(
            job.settings.model_dump_json(exclude_none=True),
            str(job.input_path),
            str(output),
            str(job.job_dir),
        )
        for event in steps:
            if job.cancel_event.is_set():
                _finish(job, S.JobState.cancelled, {"type": "cancelled", "message": "cancelled"})
                break
            if event["type"] == "failed":
                job.error = event["message"]
                _finish(job, S.JobState.error, {"type": "error", "message": job.error})
            elif event["type"] == "finished":
                job.output_path = Path(event["output"])
                job.cli_hint = event["cli"]
                job.last_pct = 1.0
                (job.job_dir / "output_name.txt").write_text(job.output_path.name, "utf-8")
                display = job.job_dir / "display.png"
                S._make_preview(job.output_path, display, max_edge=4096)
                _finish(
                    job,
                    S.JobState.done,
                    {
                        "type": "done",
                        "pct": 1.0,
                        "message": "done",
                        "result": job.output_path.name,
                        "display": display.name,
                        "cli": job.cli_hint,
                    },
                )
            else:
                if event.get("pct") is not None:
                    job.last_pct = float(event["pct"])
                S._push_event(job, event)
    except Exception as exc:  # noqa: BLE001 — GPU quota or allocation failure
        job.error = str(exc)
        _finish(job, S.JobState.error, {"type": "error", "message": job.error})
    finally:
        with _running_lock:
            _running.discard(job_id)
        S._purge_expired_jobs()
    return job.state.value


SAMPLE_DIR = S.JOBS_ROOT / rules.SAMPLE_ID


def _build_sample() -> None:
    """Make the example a first-time visitor sees. Runs once at startup, on CPU.

    It is never in the in-memory job list, so job expiry does not remove it.
    """
    request = urllib.request.Request(rules.SAMPLE_URL, headers={"User-Agent": "tileupscale-demo"})
    with urllib.request.urlopen(request, timeout=30) as reply:
        shown = Image.open(io.BytesIO(reply.read())).convert("RGB")
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    source = SAMPLE_DIR / "input.png"
    # The website image is the small crop enlarged without smoothing; shrink it back.
    small = shown.resize((rules.SAMPLE_EDGE, rules.SAMPLE_EDGE), Image.Resampling.NEAREST)
    # Cut the rows that carry the website's captions.
    small.crop((0, 3, rules.SAMPLE_EDGE, rules.SAMPLE_EDGE - 3)).save(source)
    cfg = UpscaleConfig(
        input=source,
        output=SAMPLE_DIR / "result.png",
        scale=4.0,
        model="RealESRGAN_x4plus",
        device="cpu",
        quiet=True,
    )
    result = execute(cfg, echo=lambda _m: None)
    S._make_preview(source, SAMPLE_DIR / "preview.png")
    S._make_preview(result, SAMPLE_DIR / "display.png", max_edge=4096)


try:
    _build_sample()
except Exception as exc:  # noqa: BLE001 — the demo works without the example
    print(f"Example not built: {exc}")

app = gr.Server()
app.api(name="run_job", concurrency_limit=4)(run_job)


@app.middleware("http")
async def demo_guard(request: Request, call_next):
    """Default-deny for the local app's API; add the demo script to its pages."""
    path = request.url.path
    guarded = path.startswith("/api/") or path == "/mcp"
    if guarded and not rules.allowed(request.method, path):
        return JSONResponse(
            {"detail": rules.blocked_reason(path, S._prefer_locale(request))},
            status_code=403,
            headers={"X-Demo-Blocked": "1"},
        )
    response = await call_next(request)
    is_page = "text/html" in response.headers.get("content-type", "")
    if request.method != "GET" or not is_page or path.startswith(("/gradio_api", "/ui/")):
        return response
    if response.status_code != 200:
        return response
    body = b"".join([chunk async for chunk in response.body_iterator])
    body = body.replace(b"<head>", b'<head><script src="/demo/demo.js"></script>', 1)
    headers = {
        k: v
        for k, v in response.headers.items()
        if k.lower() not in ("content-length", "etag", "last-modified", "accept-ranges")
    }
    return Response(body, status_code=200, headers=headers)


# --- routes that replace the local app's versions (registered first, so they win) ---


@app.get("/demo/demo.js")
def demo_js(request: Request) -> Response:
    script = Path(__file__).with_name("demo.js").read_text("utf-8")
    return Response(
        script.replace("__DEMO_LANG__", S._prefer_locale(request)),
        media_type="text/javascript",
        headers={"Cache-Control": "no-store"},  # differs per visitor language
    )


@app.get("/demo/sample.png")
def sample() -> FileResponse:
    if not (SAMPLE_DIR / "display.png").is_file():
        raise HTTPException(404, "No example")
    return FileResponse(SAMPLE_DIR / "input.png", media_type="image/png")


@app.post("/api/jobs")
async def create_job(
    request: Request, file: UploadFile = File(...), settings: str = Form("{}")
) -> dict:
    try:
        clean = rules.clean_settings(json.loads(settings or "{}"))
        with Image.open(file.file) as image:
            width, height = image.size
        file.file.seek(0)
        rules.check_input(width, height)
        crop = clean.get("crop")
        if crop:
            width, height = min(int(crop["w"]), width), min(int(crop["h"]), height)
        paper = json.loads(settings or "{}").get("print_size")
        if paper:  # turned into pixels here, so the size limit below sees it
            box = parse_print_size(paper, int(json.loads(settings).get("print_dpi") or 300))
            clean["target_size"] = target_size_for_print(width, height, *box)
        sizing = {k: clean.get(k) for k in ("scale", "target_size", "width", "height")}
        if all(v is None for v in sizing.values()):
            sizing["scale"] = clean["scale"] = 4.0
        probe = UpscaleConfig(**sizing)
        rules.check_output(*resolve_scale_and_targets(probe, width, height))
    except HTTPException:
        raise
    except rules.Refused as exc:
        raise HTTPException(400, exc.text(S._prefer_locale(request))) from exc
    except Exception as exc:  # noqa: BLE001 — bad JSON, unreadable image, over limit
        raise HTTPException(400, str(exc)) from exc
    _drop_stale_pending()
    created = await job_routes.create_job(file=file, settings=json.dumps(clean))
    return {"id": created["id"]}


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    job = S._get_job(job_id)
    job.cancel_event.set()
    (job.job_dir / rules.CANCEL_FLAG).touch()
    if job.state == S.JobState.queued:
        _finish(job, S.JobState.cancelled, {"type": "cancelled", "message": "cancelled"})
    return {"id": job_id, "state": job.state.value}


@app.get("/api/jobs/interrupted")
def interrupted() -> dict:
    return {"jobs": []}  # never list other visitors' jobs


@app.get("/api/updates")
def updates() -> dict:
    return {"update_available": False}


@app.get("/api/models")
def models() -> list:
    return [m.model_dump() for m in S._model_info_list() if m.name in rules.MODELS]


@app.get("/api/system")
def system() -> dict:
    # The GPU exists only inside a job, so report the demo hardware, not the CPU host.
    info = gather_system_info(device="auto", fp16=False).model_dump()
    if spaces:
        info.update(
            device="cuda",
            gpu_name="ZeroGPU (shared)",
            auto_tile=256,
            vram_total_mb=None,  # the host reports an emulated figure
            vram_free_mb=None,
        )
    return info


@app.get("/api/locales/{code}")
def locale(code: str) -> dict:
    catalog = json.loads(locale_route(code).body)
    if "simple.hero_sub" in catalog:
        catalog["simple.hero_sub"] = rules.TEXT_OVERRIDES.get(code, rules.TEXT_OVERRIDES["en"])
    return catalog


# Everything else the guard allows comes from the local app unchanged.
app.router.routes.extend(S.app.router.routes)


if __name__ == "__main__":
    app.launch(ssr_mode=False)

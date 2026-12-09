"""MCP stdio server exposing upscale tools for AI agents."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from .compare import compare_models as run_model_compare
from .compare import make_contact_sheet
from .config import UpscaleConfig
from .engine import execute
from .help_content import get_help as load_help
from .help_content import list_topics
from .mcp_jobs import JobStore, McpJob
from .models import DEFAULT_WEIGHTS_DIR, add_external_model, all_models, model_status
from .schema import CropRect
from .system import gather_system_info

try:  # mcp 2.x renamed FastMCP to MCPServer and removed the old module
    from mcp.server import MCPServer as FastMCP
except ImportError:
    try:  # mcp 1.x
        from mcp.server.fastmcp import FastMCP
    except ImportError:  # pragma: no cover — optional extra
        FastMCP = None  # type: ignore[misc, assignment]

JOBS = JobStore()


def _register_job() -> tuple[str, threading.Event]:
    return JOBS.track()


def _clear_job(job_id: str) -> None:
    JOBS.untrack(job_id)


def _target_from_print(input_path: str, print_size: str, dpi: int) -> int:
    """Long-edge pixels that fit the image into ``print_size`` (such as 60x90cm) at ``dpi``."""
    from .estimate_job import image_size
    from .estimates import parse_print_size, target_size_for_print

    src_w, src_h = image_size(input_path)
    box_w, box_h = parse_print_size(print_size, dpi)
    return target_size_for_print(src_w, src_h, box_w, box_h)


def _execute_and_learn(cfg: Any) -> Path:
    from .speed_stats import run_and_learn

    return run_and_learn(cfg, execute)


def batch_dest(src: Path, out_dir: Path) -> Path:
    """Output path for a batch item that never overwrites its source."""
    dest = out_dir / src.name
    if dest.resolve() == src.resolve():
        dest = out_dir / f"{src.stem}_upscaled{src.suffix}"
    return dest


def _cfg(
    input_path: str,
    output_path: str,
    *,
    scale: float | None = 4.0,
    model: str = "RealESRGAN_x4plus",
    device: str = "auto",
    half: bool = False,
    cpu: bool = False,
    cancel_event: threading.Event | None = None,
    **extra: Any,
) -> UpscaleConfig:
    from .config_resolver import resolve_job
    from .schema import JobSettings

    target_size = extra.pop("target_size", None)
    js = JobSettings.model_validate(
        {
            "scale": scale if target_size is None else None,
            "target_size": target_size,
            "model": model,
            "device": "cpu" if cpu or device == "cpu" else device,
            "half": half,
            "quiet": True,
            **{k: v for k, v in extra.items() if k in JobSettings.model_fields},
        }
    )
    return resolve_job(
        js,
        input=Path(input_path),
        output=Path(output_path),
        quiet=True,
        cancel_event=cancel_event,
        cpu=cpu or device == "cpu",
        **{k: v for k, v in extra.items() if k not in JobSettings.model_fields},
    )


def build_mcp() -> Any:
    """Create and configure the FastMCP application (requires ``tileupscale[mcp]``)."""
    if FastMCP is None:
        raise ImportError("Install MCP support: pip install 'tileupscale[mcp]'")

    mcp = FastMCP(
        "tileupscale",
        instructions=(
            "Tools to upscale images with Real-ESRGAN / spandrel models, "
            "batch folders, compare models, and read bundled help topics."
        ),
    )

    @mcp.tool()
    def upscale_image(
        input_path: str,
        output_path: str,
        scale: float = 4.0,
        model: str = "RealESRGAN_x4plus",
        device: str = "auto",
        half: bool = False,
        target_size: int | None = None,
    ) -> dict[str, Any]:
        """Upscale one image to OUTPUT_PATH and wait. For big images use start_upscale.

        This call blocks until the file is written, which can take minutes.
        """
        job_id, cancel = _register_job()
        try:
            cfg = _cfg(
                input_path,
                output_path,
                scale=scale if target_size is None else None,
                target_size=target_size,
                model=model,
                device=device,
                half=half,
                cancel_event=cancel,
            )
            out = _execute_and_learn(cfg)
            return {"job_id": job_id, "status": "done", "output": str(out)}
        except Exception as exc:  # noqa: BLE001
            return {"job_id": job_id, "status": "error", "error": str(exc)}
        finally:
            _clear_job(job_id)

    @mcp.tool()
    def inspect_image(input_path: str) -> dict[str, Any]:
        """Read-only facts about an image: size, print sizes at 72-600 DPI, a model suggestion.

        Call this first. It writes nothing and does not run a model.
        """
        from .image_report import inspect_image_report

        try:
            return {"status": "ok", **inspect_image_report(input_path)}
        except Exception as exc:  # noqa: BLE001
            return {"status": "error", "error": str(exc)}

    @mcp.tool()
    def start_upscale(
        input_path: str,
        output_path: str,
        scale: float | None = None,
        target_size: int | None = None,
        print_size: str | None = None,
        dpi: int = 300,
        model: str = "RealESRGAN_x4plus",
        device: str = "auto",
        half: bool = False,
    ) -> dict[str, Any]:
        """Start an upscale in the background and return a job_id at once.

        Give ``scale``, ``target_size`` (long edge in pixels) or ``print_size`` such as
        ``60x90cm`` with ``dpi``; default 4x. Poll job_status until state is done, error or
        cancelled. Jobs run one at a time; extra jobs wait as queued.
        """
        try:
            given = [x for x in (scale, target_size, print_size) if x is not None]
            if len(given) > 1:
                return {
                    "status": "error",
                    "error": "Give only one of scale, target_size or print_size",
                }
            if not Path(input_path).is_file():
                return {"status": "error", "error": f"No such image file: {input_path}"}
            if print_size:
                target_size = _target_from_print(input_path, print_size, dpi)
            elif scale is None and target_size is None:
                scale = 4.0

            def build(cancel: threading.Event) -> Any:
                return _cfg(
                    input_path,
                    output_path,
                    scale=scale if target_size is None else None,
                    target_size=target_size,
                    model=model,
                    device=device,
                    half=half,
                    cancel_event=cancel,
                )

            build(threading.Event())  # reject a bad model, size or path now, not in the queue

            def run(job: McpJob) -> Path:
                from .engine import execute as run_execute
                from .speed_stats import run_and_learn

                cfg = build(job.cancel)
                return run_and_learn(cfg, lambda c: run_execute(c, on_progress=job.update))

            job = JOBS.submit(run, label=Path(input_path).name)
            return {"status": "ok", "job_id": job.id, "state": job.state}
        except Exception as exc:  # noqa: BLE001
            return {"status": "error", "error": str(exc)}

    @mcp.tool()
    def job_status(job_id: str) -> dict[str, Any]:
        """State, progress (pct 0-1), eta_s, and output path of a start_upscale job."""
        return JOBS.status(job_id)

    @mcp.tool()
    def list_jobs(limit: int = 20) -> dict[str, Any]:
        """Newest-first list of this session's background jobs."""
        return {"jobs": JOBS.list(max(1, min(limit, 50)))}

    @mcp.tool()
    def estimate_upscale(
        input_path: str,
        scale: float | None = None,
        target_size: int | None = None,
        model: str = "RealESRGAN_x4plus",
        device: str = "auto",
        half: bool = False,
        tile: int | None = None,
        print_size: str | None = None,
        dpi: int = 300,
    ) -> dict[str, Any]:
        """Dry run: output size, pass count, time range and resource check. Nothing is written.

        Give ``scale`` or ``target_size`` (long edge in pixels), or ``print_size``
        such as ``60x90cm`` with ``dpi``. Defaults to 4x.
        """
        from .estimate_job import estimate_job

        try:
            if print_size:
                if scale is not None or target_size is not None:
                    return {"status": "error", "error": "Use print_size or scale/target_size, not both"}
                target_size = _target_from_print(input_path, print_size, dpi)
            elif scale is None and target_size is None:
                scale = 4.0
            report = estimate_job(
                input_path,
                scale=scale,
                target_size=target_size,
                model=model,
                device=device,
                half=half,
                tile=tile,
            )
            return {"status": "ok", **report}
        except Exception as exc:  # noqa: BLE001
            return {"status": "error", "error": str(exc)}

    @mcp.tool()
    def batch_upscale(
        input_dir: str,
        output_dir: str,
        scale: float = 4.0,
        model: str = "RealESRGAN_x4plus",
        device: str = "auto",
        half: bool = False,
    ) -> dict[str, Any]:
        """Upscale all images in INPUT_DIR into OUTPUT_DIR (non-recursive) and wait.

        Blocks until the whole folder is done; a source file is never overwritten.
        """
        from .cli import IMAGE_GLOBS

        ind = Path(input_dir)
        outd = Path(output_dir)
        outd.mkdir(parents=True, exist_ok=True)
        files: list[Path] = []
        for pattern in IMAGE_GLOBS:
            files.extend(sorted(ind.glob(pattern)))
            files.extend(sorted(ind.glob(pattern.upper())))
        seen: set[Path] = set()
        unique = []
        for f in files:
            if f not in seen:
                seen.add(f)
                unique.append(f)
        if not unique:
            return {"status": "error", "error": f"No images in {input_dir}"}

        job_id, cancel = _register_job()
        results: list[dict[str, Any]] = []
        try:
            for src in unique:
                if cancel.is_set():
                    return {"job_id": job_id, "status": "cancelled", "results": results}
                dest = batch_dest(src, outd)
                cfg = _cfg(
                    str(src),
                    str(dest),
                    scale=scale,
                    model=model,
                    device=device,
                    half=half,
                    cancel_event=cancel,
                )
                try:
                    path = _execute_and_learn(cfg)
                    results.append({"input": str(src), "output": str(path), "ok": True})
                except Exception as exc:  # noqa: BLE001
                    results.append({"input": str(src), "ok": False, "error": str(exc)})
            return {"job_id": job_id, "status": "done", "results": results}
        finally:
            _clear_job(job_id)

    @mcp.tool(name="compare_models")
    def compare_models_mcp(
        input_path: str,
        output_dir: str,
        crop: str,
        models: str,
        scale: float = 4.0,
        device: str = "auto",
        half: bool = False,
    ) -> dict[str, Any]:
        """Compare comma-separated MODELS on crop region ``x,y,w,h``."""
        from .geometry import parse_crop

        try:
            x, y, w, h = parse_crop(crop)
        except ValueError as exc:
            return {"status": "error", "error": str(exc)}
        names = [m.strip() for m in models.split(",") if m.strip()]
        rect = CropRect(x=x, y=y, w=w, h=h)
        rows = run_model_compare(
            Path(input_path),
            Path(output_dir),
            models=names,
            crop=rect,
            scale=scale,
            device=device,
            half=half,
        )
        sheet = make_contact_sheet(
            Path(input_path), rows, Path(output_dir) / "compare_sheet.png", crop=rect
        )
        return {
            "status": "done",
            "results": rows,
            "contact_sheet": str(sheet) if sheet else None,
        }

    @mcp.tool()
    def list_models(weights_dir: str | None = None) -> dict[str, Any]:
        """List built-in and external models with download status."""
        wdir = Path(weights_dir) if weights_dir else DEFAULT_WEIGHTS_DIR
        catalog = all_models(wdir)
        items = []
        for name, meta in sorted(catalog.items()):
            items.append(
                {
                    "name": name,
                    "status": model_status(name, wdir),
                    "scale": meta.get("scale", 4),
                    "description": meta.get("description", ""),
                }
            )
        return {"models": items}

    @mcp.tool()
    def add_model(
        name: str,
        url_or_path: str,
        scale: int = 4,
        sha256: str | None = None,
        weights_dir: str | None = None,
    ) -> dict[str, Any]:
        """Register an external model from URL or local path."""
        from .models import validate_model_name

        validate_model_name(name)
        wdir = Path(weights_dir) if weights_dir else DEFAULT_WEIGHTS_DIR
        p = Path(url_or_path)
        if p.exists():
            add_external_model(name, path=str(p), scale=scale, sha256=sha256, weights_dir=wdir)
        else:
            add_external_model(name, url=url_or_path, scale=scale, sha256=sha256, weights_dir=wdir)
        return {"name": name, "status": model_status(name, wdir)}

    @mcp.tool()
    def system_info(device: str = "auto", half: bool = False) -> dict[str, Any]:
        """Report device, VRAM, RAM, and recommended tile size."""
        info = gather_system_info(device=device, fp16=half)
        return info.model_dump()

    @mcp.tool()
    def doctor(device: str = "auto", half: bool = False) -> dict[str, Any]:
        """Health report for this machine: device, memory, disk, models, and advice."""
        from .system import run_doctor

        return run_doctor(device=device, half=half)

    @mcp.tool()
    def get_help(topic: str = "mcp", lang: str = "en") -> dict[str, str]:
        """Return markdown help for a topic (see list in /api/help)."""
        body = load_help(topic, lang)
        return {"topic": topic, "lang": lang, "markdown": body}

    @mcp.tool()
    def cancel_job(job_id: str) -> dict[str, str]:
        """Cancel a queued or running job (start_upscale, upscale_image or batch_upscale)."""
        return {"status": JOBS.cancel(job_id), "job_id": job_id}

    return mcp


def mcp_tool_catalog() -> dict[str, Any]:
    """JSON catalog for HTTP ``GET /mcp`` (no MCP session required)."""
    topics = list_topics("en")
    tools = [
        "upscale_image",
        "inspect_image",
        "estimate_upscale",
        "start_upscale",
        "job_status",
        "list_jobs",
        "batch_upscale",
        "compare_models",
        "list_models",
        "add_model",
        "system_info",
        "doctor",
        "get_help",
        "cancel_job",
    ]
    return {
        "transport_stdio": "tileupscale mcp",
        "tools": tools,
        "help_topics": topics,
        "note": "Streamable HTTP MCP can be enabled via FastMCP; stdio is the default agent transport.",
    }


def run_stdio() -> None:
    """Entry point for ``tileupscale mcp``."""
    build_mcp().run(transport="stdio")


def mount_mcp_on_fastapi(app: Any) -> None:
    """Attach ``GET /mcp`` info route to an existing FastAPI app."""
    from fastapi import FastAPI

    if not isinstance(app, FastAPI):
        return

    @app.get("/mcp")
    def _mcp_note() -> dict[str, Any]:
        return mcp_tool_catalog()

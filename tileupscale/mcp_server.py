"""MCP stdio server exposing upscale tools for AI agents."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field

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

# Parameter descriptions shared by several tools, so every tool explains them the same way.
InputPath = Annotated[
    str,
    Field(
        description="Absolute path of the source image (PNG, JPEG, WebP, TIFF, BMP, TGA, PSD or "
        "JPEG 2000). The file is only read, never changed."
    ),
]
OutputPath = Annotated[
    str,
    Field(
        description="Path of the upscaled image to write. The extension picks the format (use "
        ".tiff above about 20000 px). A file already there is replaced, so pick a path that is "
        "not the input."
    ),
]
Scale = Annotated[
    float | None,
    Field(
        description="Enlargement factor, for example 2 or 4 (default 4). Above 4 it runs several "
        "passes. Give only one of scale, target_size or print_size."
    ),
]
TargetSize = Annotated[
    int | None,
    Field(description="Wanted length of the longer image edge in pixels, for example 8000."),
]
PrintSize = Annotated[
    str | None,
    Field(
        description="Wanted print size such as 60x90cm, 8.5x11in or 200x300mm. The image is fitted "
        "inside it at the given dpi, keeping its shape."
    ),
]
Dpi = Annotated[
    int, Field(description="Print resolution used with print_size (default 300).")
]
Model = Annotated[
    str,
    Field(
        description="Model name from list_models (default RealESRGAN_x4plus, a general photo "
        "model). inspect_image suggests one for a given image."
    ),
]
Device = Annotated[
    str,
    Field(description="auto (default), cuda, mps or cpu. Use cpu to avoid the GPU."),
]
Half = Annotated[
    bool,
    Field(description="Use half precision (fp16) on a CUDA GPU: faster and lighter, default off."),
]
JobId = Annotated[
    str, Field(description="The job_id returned by start_upscale, upscale_image or batch_upscale.")
]
WeightsDir = Annotated[
    str | None,
    Field(description="Folder with model files. Leave empty to use the default models folder."),
]


def _hint(
    *,
    read_only: bool = False,
    destructive: bool = False,
    idempotent: bool = False,
    open_world: bool = False,
) -> Any:
    """MCP tool annotations; older ``mcp`` packages without them get ``None``."""
    try:
        from mcp.types import ToolAnnotations
    except ImportError:  # pragma: no cover
        return None
    return ToolAnnotations(
        readOnlyHint=read_only,
        destructiveHint=destructive,
        idempotentHint=idempotent,
        openWorldHint=open_world,
    )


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
            "Upscale images locally with Real-ESRGAN, HAT, SPAN and other models; nothing is "
            "uploaded. Typical flow: inspect_image, then estimate_upscale, then start_upscale and "
            "poll job_status until it is done. Use upscale_image or batch_upscale only for small "
            "jobs, because they block until finished. list_models shows models, compare_models "
            "tests several on a crop, doctor and system_info describe this machine."
        ),
    )

    @mcp.tool(annotations=_hint(destructive=True, idempotent=True, open_world=True))
    def upscale_image(
        input_path: InputPath,
        output_path: OutputPath,
        scale: Annotated[
            float, Field(description="Enlargement factor, default 4. Ignored if target_size is set.")
        ] = 4.0,
        model: Model = "RealESRGAN_x4plus",
        device: Device = "auto",
        half: Half = False,
        target_size: TargetSize = None,
    ) -> dict[str, Any]:
        """Upscale one image and wait until the result file is written.

        Use this only for small images (a few megapixels) or when your client cannot poll. For
        anything larger use start_upscale, which returns at once and can be cancelled; this call
        blocks for as long as the job runs, which can be minutes. Writes output_path (replacing
        any file there); the source is untouched. A missing model is downloaded on first use.

        Returns job_id, status ("done" or "error") and the output path, or an error message.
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

    @mcp.tool(annotations=_hint(read_only=True, idempotent=True))
    def inspect_image(input_path: InputPath) -> dict[str, Any]:
        """Read facts about one image before upscaling it: size, print sizes, model suggestion.

        Call this first. It only reads the file: nothing is written and no model runs, so it is
        quick. Use estimate_upscale instead when you already know the target and want the time
        and memory it needs.

        Returns width, height, megapixels, format, alpha and bit depth, the print size at 72, 150,
        300 and 600 DPI (inches and cm), the largest scale the 200 megapixel limit allows, the
        suggested model with the reason, and a one-line recommendation.
        """
        from .image_report import inspect_image_report

        try:
            return {"status": "ok", **inspect_image_report(input_path)}
        except Exception as exc:  # noqa: BLE001
            return {"status": "error", "error": str(exc)}

    @mcp.tool(annotations=_hint(destructive=True, idempotent=True, open_world=True))
    def start_upscale(
        input_path: InputPath,
        output_path: OutputPath,
        scale: Scale = None,
        target_size: TargetSize = None,
        print_size: PrintSize = None,
        dpi: Dpi = 300,
        model: Model = "RealESRGAN_x4plus",
        device: Device = "auto",
        half: Half = False,
    ) -> dict[str, Any]:
        """Start upscaling one image in the background and return a job_id immediately.

        This is the normal way to upscale: it does not block, shows progress and can be
        cancelled. Give one of scale, target_size or print_size (default 4x). The inputs are
        checked at once, so a bad path, model or size is reported here and no job is created.
        Jobs run one at a time on this machine; a later job waits as "queued". Poll job_status
        every 5 to 10 seconds, and stop a job with cancel_job. Writes output_path when the job
        finishes (replacing any file there); the source is untouched. A missing model is
        downloaded on first use. Use upscale_image instead only for a tiny image.

        Returns status "ok" with job_id and state, or status "error" with a message.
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

    @mcp.tool(annotations=_hint(read_only=True, idempotent=True))
    def job_status(job_id: JobId) -> dict[str, Any]:
        """Check one background job: its state, progress and, when finished, its output file.

        Poll this after start_upscale until state is "done", "error" or "cancelled". It changes
        nothing. Use list_jobs when you have lost the job_id.

        Returns state ("queued", "running", "done", "error" or "cancelled"), pct (0 to 1), message,
        eta_s (seconds left, once known), elapsed_s, queued_ahead (jobs before it, while queued),
        output (the file path, when done) and error (when failed). An unknown job_id returns
        status "not_found"; jobs are kept in memory only for the length of this session.
        """
        return JOBS.status(job_id)

    @mcp.tool(annotations=_hint(read_only=True, idempotent=True))
    def list_jobs(
        limit: Annotated[
            int, Field(description="How many of the newest jobs to return (1 to 50, default 20).")
        ] = 20,
    ) -> dict[str, Any]:
        """List this session's background jobs, newest first, with the same fields as job_status.

        Use it to find a job_id you no longer have. It changes nothing. Only jobs started with
        start_upscale appear, and only until the server stops.

        Returns {"jobs": [...]}, each entry with job_id, state, pct, message, eta_s, elapsed_s,
        label (the input file name) and, when known, output or error.
        """
        return {"jobs": JOBS.list(max(1, min(limit, 50)))}

    @mcp.tool(annotations=_hint(read_only=True, idempotent=True))
    def estimate_upscale(
        input_path: InputPath,
        scale: Scale = None,
        target_size: TargetSize = None,
        model: Model = "RealESRGAN_x4plus",
        device: Device = "auto",
        half: Half = False,
        tile: Annotated[
            int | None,
            Field(description="Tile size in pixels. Leave empty to choose one from the GPU memory."),
        ] = None,
        print_size: PrintSize = None,
        dpi: Dpi = 300,
    ) -> dict[str, Any]:
        """Dry run of an upscale: output size, passes, time range and whether memory and disk suffice.

        Call it before start_upscale on a big image or a large scale. Nothing is written and no
        model runs. Give one of scale, target_size or print_size (default 4x). Use inspect_image
        instead when you only need facts about the source image.

        Returns the output size in pixels and megapixels, the number of passes, the tile size,
        the estimated time range in seconds (seconds_low and seconds_high), whether the GPU
        memory fits (vram_fit), ok or blocked, and a list of checks with warnings, for example a
        target above the 200 megapixel limit.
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

    @mcp.tool(annotations=_hint(destructive=True, idempotent=True, open_world=True))
    def batch_upscale(
        input_dir: Annotated[
            str,
            Field(description="Folder with the images to upscale. Subfolders are not searched."),
        ],
        output_dir: Annotated[
            str,
            Field(
                description="Folder for the results; created if missing. Each result keeps the "
                "source file name, with _upscaled added when the folder is the input folder."
            ),
        ],
        scale: Annotated[float, Field(description="Enlargement factor for every image, default 4.")] = 4.0,
        model: Model = "RealESRGAN_x4plus",
        device: Device = "auto",
        half: Half = False,
    ) -> dict[str, Any]:
        """Upscale every image in a folder, one after another, and wait until all are done.

        Use it for a small folder. It blocks for the whole run, and for large images or many files
        start_upscale per file is better because it reports progress and can be stopped. A source
        file is never overwritten, but files already in output_dir with the same name are replaced.
        cancel_job can stop it between images if your client sends it while the call runs.

        Returns job_id, status ("done", "cancelled" or "error") and one result per image with its
        input, output and either ok true or an error message.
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

    @mcp.tool(
        name="compare_models",
        annotations=_hint(idempotent=True, open_world=True),
    )
    def compare_models_mcp(
        input_path: InputPath,
        output_dir: Annotated[
            str,
            Field(description="Folder for the cropped results and compare_sheet.png; created if missing."),
        ],
        crop: Annotated[
            str,
            Field(
                description="Region to compare as x,y,width,height in source pixels, for example "
                "100,200,256,256. Keep it small; every model runs on this crop only."
            ),
        ],
        models: Annotated[
            str,
            Field(description="Comma-separated model names from list_models, for example RealESRGAN_x4plus,4x-UltraSharp."),
        ],
        scale: Annotated[float, Field(description="Enlargement factor for the crop, default 4.")] = 4.0,
        device: Device = "auto",
        half: Half = False,
    ) -> dict[str, Any]:
        """Run several models on one small crop and build a labelled side-by-side contact sheet.

        Use it to choose a model before upscaling the whole image: it is much faster than a full
        run. It writes the upscaled crops and compare_sheet.png into output_dir; the source is
        untouched. Missing models are downloaded on first use. For a single quick suggestion use
        inspect_image instead.

        Returns status, one result row per model and the contact_sheet path. A bad crop
        returns status "error".
        """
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

    @mcp.tool(annotations=_hint(read_only=True, idempotent=True))
    def list_models(weights_dir: WeightsDir = None) -> dict[str, Any]:
        """List the models you can use with the other tools, and which are already downloaded.

        Call it to get valid names for the model parameter. It only reads; nothing is downloaded.
        Use add_model to register another one.

        Returns, per model, its name, status ("installed", "not_downloaded" or "failed"), scale
        (the model's native factor, usually 4) and a short description.
        """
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

    @mcp.tool(annotations=_hint(idempotent=True))
    def add_model(
        name: Annotated[
            str,
            Field(description="Name to give the model, letters, digits, dot, dash and underscore only."),
        ],
        url_or_path: Annotated[
            str,
            Field(
                description="https link (from an allowed download host such as Hugging Face) or the "
                "path of a weights file (.pth, .safetensors or .onnx) that is already inside the "
                "models folder. A link is downloaded when the model is first used."
            ),
        ],
        scale: Annotated[
            int, Field(description="Native enlargement of the model, usually 4 (some are 2 or 8).")
        ] = 4,
        sha256: Annotated[
            str | None,
            Field(description="Expected SHA-256 of the file, to verify a download. Optional but recommended."),
        ] = None,
        weights_dir: WeightsDir = None,
    ) -> dict[str, Any]:
        """Register an extra model so the other tools can use it by name.

        Use it for a model not listed by list_models. It only records the model: a local file
        is used where it is (it must already be in the models folder), and a link is downloaded
        the first time the model runs. A name that belongs to a built-in model is refused.
        Models are community files; add only ones you trust.

        Returns the name and its status ("installed" or "not_downloaded"); a bad name, link or
        path raises an error.
        """
        from .models import validate_model_name

        validate_model_name(name)
        wdir = Path(weights_dir) if weights_dir else DEFAULT_WEIGHTS_DIR
        p = Path(url_or_path)
        if p.exists():
            add_external_model(name, path=str(p), scale=scale, sha256=sha256, weights_dir=wdir)
        else:
            add_external_model(name, url=url_or_path, scale=scale, sha256=sha256, weights_dir=wdir)
        return {"name": name, "status": model_status(name, wdir)}

    @mcp.tool(annotations=_hint(read_only=True, idempotent=True))
    def system_info(device: Device = "auto", half: Half = False) -> dict[str, Any]:
        """Report this machine's raw compute numbers only, with no judgement.

        Prefer doctor: it returns these same numbers (under "system") plus a verdict and advice.
        Use system_info only when you need just the numbers and nothing else. Read-only and quick.

        Returns the device in use, GPU name, VRAM total and free, RAM total and available, free disk
        space, the recommended tile size, the models folder and the backend (torch or onnx).
        """
        info = gather_system_info(device=device, fp16=half)
        return info.model_dump()

    @mcp.tool(annotations=_hint(read_only=True, idempotent=True))
    def doctor(device: Device = "auto", half: Half = False) -> dict[str, Any]:
        """Check whether this machine is ready to upscale and say what to fix.

        Read-only. The first tool to call when upscaling is slow, fails, or before a very large
        job. It includes everything system_info reports, under "system".

        Returns healthy (true or false), a list of checks (device, GPU memory, RAM, disk, models),
        each marked ok or warn with a detail, plain advice for every warning, the recommended tile
        size, the installed models and the raw numbers (system).
        """
        from .system import run_doctor

        return run_doctor(device=device, half=half)

    @mcp.tool(annotations=_hint(read_only=True, idempotent=True))
    def get_help(
        topic: Annotated[
            str,
            Field(
                description="Help topic such as mcp, size, crop, model, filters, output, batch, "
                "resume, quality or presets (default mcp)."
            ),
        ] = "mcp",
        lang: Annotated[str, Field(description="Language code: en (default) or pl.")] = "en",
    ) -> dict[str, str]:
        """Return a page of the built-in manual as markdown.

        Use it when you need detail the tool descriptions do not give, such as how sizes or
        quality settings work. Read-only. Start with the default topic "mcp" for how these tools
        fit together.

        Returns the topic, the language and the markdown text.
        """
        body = load_help(topic, lang)
        return {"topic": topic, "lang": lang, "markdown": body}

    @mcp.tool(annotations=_hint(destructive=True, idempotent=True))
    def cancel_job(job_id: JobId) -> dict[str, str]:
        """Stop a job that has not finished yet.

        A queued job is cancelled before it starts; a running one stops at the next tile, so
        it may take a moment, and its partial output is discarded. Calling it again, or on a
        finished job, is harmless. Check the outcome with job_status. It cannot be undone:
        start the job again to redo the work.

        Returns status: "cancelled" (was queued), "cancelling" (running, stopping now),
        "finished" (nothing to stop) or "not_found" (unknown job_id).
        """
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

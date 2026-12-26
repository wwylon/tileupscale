"""CLI entry point for the upscale."""

from __future__ import annotations

import contextlib
import shlex
from collections.abc import Iterator
from pathlib import Path

import click

from .config import UpscaleConfig
from .engine import execute
from .job_prep import plan_output
from .models import (
    DEFAULT_WEIGHTS_DIR,
    MODELS,
    add_external_model,
    all_models,
    ensure_model,
    model_status,
)
from .naming import OutputExists
from .pipeline import DEFAULT_DISK_INTERMEDIATE_THRESHOLD
from .schema import FilterSettings, NamePattern, OnExists

# ``watch`` stops retrying an unchanged file after this many failures.
WATCH_MAX_ATTEMPTS = 3


def settings_to_cli(cfg: UpscaleConfig) -> str:
    """Build an equivalent CLI command string for the UI."""
    parts = ["tileupscale", str(cfg.input or "INPUT"), str(cfg.output or "OUTPUT")]
    if cfg.scale is not None:
        parts += ["--scale", str(cfg.scale)]
    if cfg.target_size is not None:
        parts += ["--target-size", str(cfg.target_size)]
    if cfg.algorithm:
        parts += ["--algorithm", cfg.algorithm]
    else:
        parts += ["--model", cfg.model]
    if cfg.crop:
        x, y, w, h = cfg.crop
        parts += ["--crop", f"{x},{y},{w},{h}"]
    if cfg.strength != 1.0:
        parts += ["--strength", str(cfg.strength)]
    if cfg.denoise is not None:
        parts += ["--denoise", str(cfg.denoise)]
    if cfg.blend_model:
        parts += ["--blend-model", cfg.blend_model, "--blend", str(cfg.blend)]
    if cfg.format != "auto":
        parts += ["--format", cfg.format]
    if cfg.quality != 90:
        parts += ["--quality", str(cfg.quality)]
    f = cfg.filters or FilterSettings()
    if f.pre_denoise:
        parts += ["--pre-denoise", str(f.pre_denoise)]
    if f.jpeg_clean:
        parts += ["--jpeg-clean", str(f.jpeg_clean)]
    if f.deblur:
        parts += ["--deblur", str(f.deblur)]
    if f.edge:
        parts += ["--edge", str(f.edge)]
    if f.grain:
        parts += ["--grain", str(f.grain)]
    if f.color_contrast:
        parts += ["--color-contrast", str(f.color_contrast)]
    if f.halo_reduce:
        parts += ["--halo-reduce", str(f.halo_reduce)]
    if str(cfg.bit_depth) != "8":
        parts += ["--bit-depth", str(cfg.bit_depth)]
    if cfg.export_tiles:
        parts += ["--export-tiles", str(cfg.export_tiles)]
    if cfg.batch_size > 1:
        parts += ["--batch-size", str(cfg.batch_size)]
    if cfg.draft:
        parts.append("--draft")
    if cfg.keep_metadata:
        parts.append("--keep-metadata")
    if cfg.half is not None:
        parts.append("--half" if cfg.half else "--no-half")
    if cfg.cpu:
        parts.append("--cpu")
    if cfg.fast:
        parts.append("--fast")
    if cfg.sr_alpha:
        parts.append("--sr-alpha")
    if cfg.tile != "auto":
        parts += ["--tile", str(cfg.tile)]
    if cfg.overlap != 32:
        parts += ["--overlap", str(cfg.overlap)]
    if cfg.tiff_compression and cfg.tiff_compression != "lzw":
        parts += ["--tiff-compression", cfg.tiff_compression]
    if cfg.device not in ("auto", None) and not cfg.cpu:
        parts += ["--device", str(cfg.device)]
    if f.seamless:
        parts.append("--seamless")
    v = cfg.vectorize
    if v is not None and (
        cfg.algorithm == "vectorize_scale"
        or v.engine != "vtracer"
        or v.color_precision != 6
        or v.filter_speckle != 4
        or v.corner_threshold != 60
        or v.mode != "spline"
        or getattr(v, "max_trace_edge", 1024) != 1024
    ):
        if v.engine != "vtracer":
            parts += ["--vectorize-engine", v.engine]
        if v.color_precision != 6:
            parts += ["--vectorize-color-precision", str(v.color_precision)]
        if v.filter_speckle != 4:
            parts += ["--vectorize-filter-speckle", str(v.filter_speckle)]
        if v.corner_threshold != 60:
            parts += ["--vectorize-corner-threshold", str(v.corner_threshold)]
        if v.mode != "spline":
            parts += ["--vectorize-mode", v.mode]
        mte = getattr(v, "max_trace_edge", 1024)
        if mte != 1024:
            parts += ["--vectorize-max-trace-edge", str(mte)]
    if cfg.name_pattern is not None:
        parts += ["--name-pattern", cfg.name_pattern.pattern]
        on_ex = getattr(cfg.name_pattern, "on_exists", None)
        if on_ex is not None and str(on_ex.value if hasattr(on_ex, "value") else on_ex) != "number":
            parts += ["--on-exists", str(on_ex.value if hasattr(on_ex, "value") else on_ex)]
    return " ".join(shlex.quote(part) for part in parts)


def _common_options(fn):
    opts = [
        click.option("--scale", "-s", type=float, default=None),
        click.option("--target-size", "-t", type=int, default=None),
        click.option(
            "--print-size",
            default=None,
            metavar="WxH{cm,mm,in}",
            help=(
                "Print size such as 60x90cm or 8.5x11in; the image is scaled to fit "
                "inside it at --dpi (aspect ratio kept). Replaces --scale/--target-size."
            ),
        ),
        click.option("--dpi", type=int, default=300, show_default=True, help="DPI for --print-size."),
        click.option("--model", "-m", default="RealESRGAN_x4plus", show_default=True),
        click.option(
            "--algorithm",
            default=None,
            type=str,
            help=(
                "Classical / plugin resize instead of a neural model. "
                "Built-in: nearest, bilinear, bicubic, lanczos2, lanczos3. "
                "Paper: texture_residual, vectorize_scale (needs upscale[vectorize]). "
                "Or any name registered via register_algorithm."
            ),
        ),
        click.option(
            "--gpu",
            "gpu",
            default=None,
            metavar="PRESET",
            help=(
                "GPU memory preset that picks tile size / fp16 / device for your card: "
                "cpu, 2gb, 3gb, 4gb, 6gb, 8gb, 10gb, 12gb, 16gb, 24gb, 32gb, 48gb, 80gb "
                "(a bare number like 6 also works). Explicit --tile/--device/--half win. "
                "No GPU? It still works on the CPU, just much slower."
            ),
        ),
        click.option("--tile", default="auto", show_default=True),
        click.option("--overlap", default=32, show_default=True, type=int),
        click.option(
            "--device",
            default="auto",
            show_default=True,
            metavar="[auto|cuda|cuda:N|cpu|mps]",
            help="Where to run; cuda:1 is the second GPU.",
        ),
        click.option("--cpu", is_flag=True, default=False),
        click.option(
            "--half/--no-half",
            default=None,
            help="Half precision (fp16) on NVIDIA GPUs. Default: on for RTX cards with RealESRGAN models.",
        ),
        click.option("--weights-dir", type=click.Path(path_type=Path), default=None),
        click.option(
            "--tiff-compression",
            default="lzw",
            show_default=True,
            type=click.Choice(
                ["lzw", "jpeg", "none", "deflate", "zstd"], case_sensitive=False
            ),
        ),
        click.option("--quiet", "-q", is_flag=True, default=False),
        click.option("--fast", is_flag=True, default=False),
        click.option("--sr-alpha", is_flag=True, default=False),
        click.option(
            "--disk-intermediate-threshold",
            type=int,
            default=DEFAULT_DISK_INTERMEDIATE_THRESHOLD,
            show_default=True,
        ),
        click.option("--crop", default=None, help="Crop region x,y,w,h"),
        click.option("--strength", type=float, default=1.0, show_default=True),
        click.option(
            "--denoise",
            type=click.FloatRange(0.0, 1.0),
            default=None,
            help="Denoise strength for realesr-general-x4v3 (default: off)",
        ),
        click.option("--blend-model", default=None),
        click.option("--blend", type=float, default=0.5, show_default=True),
        click.option(
            "--vectorize-engine",
            type=click.Choice(["vtracer", "autotrace"], case_sensitive=False),
            default="vtracer",
            show_default=True,
            help="vectorize_scale: tracing engine (vtracer or PyAutoTrace)",
        ),
        click.option(
            "--vectorize-color-precision",
            type=click.IntRange(1, 8),
            default=6,
            show_default=True,
            help="vectorize_scale: color bit depth (lower = flatter)",
        ),
        click.option(
            "--vectorize-filter-speckle",
            type=click.IntRange(0, 64),
            default=4,
            show_default=True,
            help="vectorize_scale: drop speckles smaller than N px",
        ),
        click.option(
            "--vectorize-corner-threshold",
            type=click.IntRange(0, 180),
            default=60,
            show_default=True,
            help="vectorize_scale: corner sensitivity (higher = sharper)",
        ),
        click.option(
            "--vectorize-mode",
            type=click.Choice(["spline", "polygon"], case_sensitive=False),
            default="spline",
            show_default=True,
            help="vectorize_scale: path style",
        ),
        click.option(
            "--vectorize-max-trace-edge",
            type=click.IntRange(256, 4096),
            default=1024,
            show_default=True,
            help="vectorize_scale: long-edge cap before tracing",
        ),
        click.option(
            "--format",
            "fmt",
            default="auto",
            show_default=True,
            type=click.Choice(
                [
                    "auto",
                    "png",
                    "jpeg",
                    "jpeg_exif",
                    "webp",
                    "tiff",
                    "bmp",
                    "tga",
                    "jp2",
                    "psd",
                    "psb",
                ],
                case_sensitive=False,
            ),
        ),
        click.option(
            "--quality",
            type=click.IntRange(1, 100),
            default=90,
            show_default=True,
        ),
        click.option(
            "--name-pattern",
            default=None,
            help="Output name pattern (default: none for single upscale; "
            "batch defaults to {stem}_{scale}x_{model}.{ext})",
        ),
        click.option(
            "--on-exists",
            default="number",
            show_default=True,
            type=click.Choice(["number", "overwrite", "skip"], case_sensitive=False),
        ),
        click.option("--pre-denoise", type=click.FloatRange(0.0, 1.0), default=0.0),
        click.option("--jpeg-clean", type=click.FloatRange(0.0, 1.0), default=0.0),
        click.option("--deblur", type=click.FloatRange(0.0, 1.0), default=0.0),
        click.option("--edge", type=click.FloatRange(0.0, 1.0), default=0.0),
        click.option("--grain", type=click.FloatRange(0.0, 1.0), default=0.0),
        click.option("--color-contrast", type=click.FloatRange(0.0, 1.0), default=0.0),
        click.option("--halo-reduce", type=click.FloatRange(0.0, 1.0), default=0.0),
        click.option("--seamless", is_flag=True, default=False),
        click.option(
            "--bit-depth",
            type=click.Choice(["8", "16", "auto"], case_sensitive=False),
            default="8",
            show_default=True,
            help="Output bit depth (16 → TIFF/PNG uint16; auto follows 16-bit inputs)",
        ),
        click.option(
            "--export-tiles",
            type=click.Choice(["dzi", "xyz"], case_sensitive=False),
            default=None,
            help="Also write a tile pyramid next to the output (dzi or xyz)",
        ),
        click.option(
            "--batch-size",
            type=click.IntRange(1, 16),
            default=1,
            show_default=True,
            help="Micro-batch tiles within a strip (VRAM-sensitive)",
        ),
        click.option(
            "--draft",
            is_flag=True,
            default=False,
            help="One model pass, then a plain resize: much faster above 4x, a little softer.",
        ),
        click.option(
            "--keep-metadata",
            is_flag=True,
            default=False,
            help="Copy EXIF data and the file date from the source (PNG, JPEG, WebP).",
        ),
        click.option(
            "--resume",
            is_flag=True,
            default=False,
            help="Save progress in a hidden folder next to the output, and continue from it "
            "if an earlier --resume run was interrupted.",
        ),
        click.option(
            "--low-priority",
            is_flag=True,
            default=False,
            help="Run in the background priority class so the computer stays responsive.",
        ),
    ]
    for opt in reversed(opts):
        fn = opt(fn)
    return fn


def _parse_crop(crop: str | None) -> tuple[int, int, int, int] | None:
    from .geometry import parse_crop

    if not crop:
        return None
    try:
        return parse_crop(crop)
    except ValueError as exc:
        raise click.UsageError(f"--{exc}") from exc


def _apply_gpu_preset(kw: dict) -> None:
    """Fold ``--gpu PRESET`` into tile/device/half unless the user set those explicitly."""
    from .presets import resolve_gpu_preset

    preset_id = kw.pop("gpu", None)
    if not preset_id:
        return
    try:
        preset = resolve_gpu_preset(str(preset_id))
    except KeyError as exc:
        raise click.UsageError(str(exc.args[0])) from exc
    if str(kw.get("tile", "auto")).lower() == "auto":
        kw["tile"] = preset.tile
    explicit_device = kw.get("cpu") or (kw.get("device") or "auto").lower() != "auto"
    if not explicit_device:
        if preset.device == "cpu":
            kw["cpu"] = True
        else:
            kw["device"] = preset.device
    if preset.half and kw.get("half") is None and not kw.get("cpu") and (kw.get("device") or "auto") != "cpu":
        kw["half"] = True


def _lower_priority() -> None:
    import os

    try:
        import psutil

        idle = getattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS", 10)
        psutil.Process().nice(idle)
    except Exception:  # noqa: BLE001 — only a courtesy, never stop the job
        if hasattr(os, "nice"):
            os.nice(10)


@contextlib.contextmanager
def _work_folder(cfg: UpscaleConfig) -> Iterator[None]:
    """For ``--resume``: keep progress beside the output until the job is finished."""
    if not cfg.resume_from_checkpoint or cfg.job_dir is not None:
        yield
        return
    import shutil

    out = plan_output(cfg)
    cfg.job_dir = out.parent / f".{out.name}.tileupscale"
    cfg.mid_pass_previews = False
    yield
    shutil.rmtree(cfg.job_dir, ignore_errors=True)


def _execute_and_learn(cfg: UpscaleConfig) -> Path:
    from .speed_stats import run_and_learn

    with _work_folder(cfg):
        return run_and_learn(cfg, execute)


def _execute_with_events(cfg: UpscaleConfig) -> None:
    """Run one job and print JSON-lines events: started, engine progress, completed/error."""
    import json as _json
    import sys
    import time

    from .speed_stats import record_cfg_run

    events_out = sys.stdout

    def emit(event: dict) -> None:
        click.echo(_json.dumps(event, default=str, ensure_ascii=False), file=events_out)

    cfg.quiet = True  # keep stdout for events only
    emit(
        {
            "type": "started",
            "input": str(cfg.input),
            "output": str(cfg.output),
            "model": cfg.model,
            "scale": cfg.scale,
            "target_size": cfg.target_size,
        }
    )
    start = time.monotonic()
    try:
        # Stray prints (model download progress, library notices) go to stderr so stdout
        # stays one JSON object per line.
        with contextlib.redirect_stdout(sys.stderr), _work_folder(cfg):
            out = execute(cfg, on_progress=emit)
    except Exception as exc:  # noqa: BLE001
        emit({"type": "error", "error": type(exc).__name__, "message": str(exc)})
        raise SystemExit(1) from exc
    seconds = time.monotonic() - start
    record_cfg_run(cfg, seconds)
    size = None
    try:
        from PIL import Image

        with Image.open(out) as im:
            size = [int(im.size[0]), int(im.size[1])]
    except Exception:  # noqa: BLE001
        pass
    emit({"type": "completed", "output": str(out), "output_size": size, "seconds": round(seconds, 1)})


def _check_print_size(input: Path | None, kw: dict) -> None:
    if not kw.get("print_size"):
        return
    if input is None:
        raise click.UsageError("--print-size needs an input image")
    if kw.get("scale") is not None or kw.get("target_size") is not None:
        raise click.UsageError("Use --print-size or --scale/--target-size, not both")


def _cfg_from_opts(input: Path | None, output: Path | None, **kw) -> UpscaleConfig:
    """Build UpscaleConfig after validating shared fields via JobSettings."""
    from .config_resolver import resolve_job
    from .schema import CropRect, JobSettings, VectorizeSettings

    _apply_gpu_preset(kw)
    _check_print_size(input, kw)
    crop = _parse_crop(kw.pop("crop", None))
    fmt = kw.pop("fmt", "auto")
    name_pattern = kw.pop("name_pattern")
    on_exists = kw.pop("on_exists")
    filters = FilterSettings(
        pre_denoise=kw.pop("pre_denoise"),
        jpeg_clean=kw.pop("jpeg_clean"),
        deblur=kw.pop("deblur"),
        edge=kw.pop("edge"),
        grain=kw.pop("grain"),
        color_contrast=kw.pop("color_contrast"),
        halo_reduce=kw.pop("halo_reduce"),
        seamless=kw.pop("seamless"),
    )
    bit_depth_raw = str(kw.pop("bit_depth", "8")).lower()
    if kw.pop("low_priority", False):
        _lower_priority()
    vectorize = VectorizeSettings(
        engine=str(kw.pop("vectorize_engine") or "vtracer").lower(),
        color_precision=kw.pop("vectorize_color_precision"),
        filter_speckle=kw.pop("vectorize_filter_speckle"),
        corner_threshold=kw.pop("vectorize_corner_threshold"),
        mode=str(kw.pop("vectorize_mode") or "spline").lower(),
        max_trace_edge=kw.pop("vectorize_max_trace_edge"),
    )
    pattern = None
    if name_pattern:
        pattern = NamePattern(pattern=name_pattern, on_exists=OnExists(on_exists))

    device = "cpu" if kw.get("cpu") else (kw.get("device") or "auto")
    payload = {
        "scale": kw.pop("scale", None),
        "target_size": kw.pop("target_size", None),
        "width": kw.pop("width", None),
        "height": kw.pop("height", None),
        "print_size": kw.pop("print_size", None) or None,
        "print_dpi": kw.pop("dpi", 300),
        "model": kw.pop("model", None) or "RealESRGAN_x4plus",
        "algorithm": kw.pop("algorithm", None),
        "tile": kw.pop("tile", "auto"),
        "overlap": kw.pop("overlap", 32),
        "device": device,
        "half": kw.pop("half", None),
        "format": fmt,
        "quality": kw.pop("quality", 90),
        "tiff_compression": kw.pop("tiff_compression", "lzw"),
        "crop": CropRect(x=crop[0], y=crop[1], w=crop[2], h=crop[3]) if crop else None,
        "strength": kw.pop("strength", 1.0),
        "denoise": kw.pop("denoise", None),
        "blend_model": kw.pop("blend_model", None),
        "blend": kw.pop("blend", 0.5),
        "filters": filters,
        "vectorize": vectorize,
        "name_pattern": pattern,
        "sr_alpha": bool(kw.pop("sr_alpha", False)),
        "fast": bool(kw.pop("fast", False)),
        "quiet": bool(kw.pop("quiet", False)),
        "bit_depth": "auto" if bit_depth_raw == "auto" else int(bit_depth_raw),
        "export_tiles": kw.pop("export_tiles", None),
        "batch_size": int(kw.pop("batch_size", 1) or 1),
        "draft": bool(kw.pop("draft", False)),
        "keep_metadata": bool(kw.pop("keep_metadata", False)),
        "disk_intermediate_threshold": kw.pop(
            "disk_intermediate_threshold", None
        ),
        "weights_dir": (
            str(wdir) if (wdir := kw.pop("weights_dir", None)) is not None else None
        ),
    }
    # Drop consumed cpu flag; device already encodes it.
    kw.pop("cpu", None)
    kw.pop("device", None)
    try:
        js = JobSettings.model_validate(payload)
    except Exception as exc:  # noqa: BLE001
        raise click.UsageError(str(exc)) from exc

    try:
        return resolve_job(
            js,
            input=input,
            output=output,
            quiet=js.quiet,
            cpu=device == "cpu",
            resume_from_checkpoint=bool(kw.pop("resume", False)),
            replace_input=str(on_exists).lower() == "overwrite",
            **kw,
        )
    except (ValueError, OSError) as exc:  # the image size is read for --print-size
        raise click.UsageError(str(exc)) from exc


class DefaultUpscaleGroup(click.Group):
    """Group that treats ``tileupscale IN OUT [opts]`` as ``tileupscale upscale IN OUT [opts]``.

    If the first argument is not a known subcommand (and not an option such as
    ``--help``), the ``upscale`` subcommand is inserted in front of it.
    """

    default_command = "upscale"

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        if args and not args[0].startswith("-") and args[0] not in self.commands:
            args = [self.default_command, *args]
        return super().parse_args(ctx, args)


@click.group(
    cls=DefaultUpscaleGroup,
    context_settings={"help_option_names": ["-h", "--help"]},
    epilog="Shortcut: `tileupscale IN OUT --scale 8` runs the `upscale` command.",
)
@click.pass_context
def cli(ctx: click.Context) -> None:
    """AI image upscaler — Real-ESRGAN with feather-blended tiles."""
    # F-018: one-shot orphan memmap/temp sweep on CLI entry (best-effort).
    try:
        from .temp_gc import sweep_orphan_temps

        sweep_orphan_temps()
    except Exception:  # noqa: BLE001
        pass


@cli.command("upscale")
@click.argument("input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("output", type=click.Path(dir_okay=False, path_type=Path))
@_common_options
@click.option("--dry-run", is_flag=True, default=False, help="Estimate size, passes, time and resources; write nothing.")
@click.option("--json", "as_json", is_flag=True, default=False, help="With --dry-run: print the report as JSON.")
@click.option(
    "--json-events",
    "json_events",
    is_flag=True,
    default=False,
    help="Print progress as one JSON object per line on stdout (for scripts and agents).",
)
def upscale_cmd(
    input: Path, output: Path, dry_run: bool, as_json: bool, json_events: bool, **kw
) -> None:
    """Upscale a single image."""
    if as_json and not dry_run:
        raise click.UsageError("--json is only used with --dry-run")
    if json_events and dry_run:
        raise click.UsageError("--json-events cannot be combined with --dry-run")
    cfg = _cfg_from_opts(input, output, **kw)
    if json_events:
        _execute_with_events(cfg)
        return
    if dry_run:
        import json as _json

        from .estimate_job import estimate_config, format_report

        try:
            report = estimate_config(cfg)
        except ValueError as exc:
            raise click.UsageError(str(exc)) from exc
        click.echo(_json.dumps(report, indent=2) if as_json else format_report(report))
        return
    _execute_and_learn(cfg)


def _list_images(input_dir: Path, *, recursive: bool = False) -> list[Path]:
    """Supported images in a folder, sorted by path."""
    from .io_utils import INPUT_SUFFIXES

    entries = input_dir.rglob("*") if recursive else input_dir.iterdir()
    return sorted(p for p in entries if p.suffix.lower() in INPUT_SUFFIXES and p.is_file())


def _run_folder_job(src: Path, output_dir: Path, kw: dict) -> str | None:
    """Process one file into output_dir. Returns error string or None."""
    cfg = _cfg_from_opts(src, output_dir / src.name, **kw)
    try:
        plan_output(cfg)  # header only: skip finished files without decoding them
    except OutputExists:
        click.echo(f"Skip {src.name} (exists)")
        return None
    except Exception:  # noqa: BLE001 — the real run below reports what is wrong
        pass
    click.echo(f"=== {src.name} ===")
    try:
        _execute_and_learn(cfg)
    except Exception as exc:  # noqa: BLE001 — one bad file must not abort the batch
        click.echo(f"Failed {src.name}: {exc}", err=True)
        return f"{src.name}: {exc}"
    return None


@cli.command("batch")
@click.argument("input_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("output_dir", type=click.Path(file_okay=False, path_type=Path))
@click.option(
    "--recursive", "-r", is_flag=True, default=False, help="Include subfolders and keep their layout."
)
@_common_options
def batch_cmd(input_dir: Path, output_dir: Path, recursive: bool, **kw) -> None:
    """Upscale all images in INPUT_DIR into OUTPUT_DIR."""
    output_dir.mkdir(parents=True, exist_ok=True)
    # Batch always uses a name pattern (explicit or default).
    if kw.get("name_pattern") is None:
        kw["name_pattern"] = "{stem}_{scale}x_{model}.{ext}"
    unique = _list_images(input_dir, recursive=recursive)
    if recursive:  # results of an earlier run inside the input folder are not inputs
        done = output_dir.resolve()
        if done != input_dir.resolve():
            unique = [p for p in unique if done not in p.resolve().parents]
    if not unique:
        raise click.UsageError(f"No images found in {input_dir}")

    errors: list[str] = []
    for src in unique:
        folder = output_dir / src.parent.relative_to(input_dir)
        folder.mkdir(parents=True, exist_ok=True)
        err = _run_folder_job(src, folder, kw)
        if err:
            errors.append(err)
    if errors:
        click.echo(f"Batch finished with {len(errors)} failure(s).", err=True)
        raise click.exceptions.Exit(1)


@cli.command("watch")
@click.argument("input_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("output_dir", type=click.Path(file_okay=False, path_type=Path))
@click.option(
    "--interval",
    type=float,
    default=2.0,
    show_default=True,
    help="Seconds between directory polls",
)
@click.option(
    "--once",
    is_flag=True,
    default=False,
    help="Process current files once then exit (for tests / cron)",
)
@_common_options
def watch_cmd(
    input_dir: Path,
    output_dir: Path,
    interval: float,
    once: bool,
    **kw,
) -> None:
    """Poll INPUT_DIR for new images and upscale them into OUTPUT_DIR."""
    import time

    if input_dir.resolve() == output_dir.resolve():
        raise click.UsageError(
            "INPUT_DIR and OUTPUT_DIR must differ: watch would upscale its own results again."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    if kw.get("name_pattern") is None:
        kw["name_pattern"] = "{stem}_{scale}x_{model}.{ext}"
    # Skip existing outputs by default so restarts do not redo work.
    if str(kw.get("on_exists", "number")).lower() == "number":
        kw["on_exists"] = "skip"

    # A file is identified by path, time and size, so an edited file is looked at again.
    processed: set[tuple[str, int, int]] = set()
    failures: dict[tuple[str, int, int], int] = {}
    click.echo(f"Watching {input_dir} → {output_dir} (interval {interval}s). Ctrl+C to stop.")
    try:
        while True:
            for src in _list_images(input_dir):
                try:
                    st = src.stat()
                except OSError:
                    continue
                key = (str(src.resolve()), st.st_mtime_ns, st.st_size)
                if key in processed:
                    continue
                err = _run_folder_job(src, output_dir, kw)
                if err is None:
                    processed.add(key)
                    continue
                failures[key] = failures.get(key, 0) + 1
                if failures[key] >= WATCH_MAX_ATTEMPTS:
                    processed.add(key)
                    click.echo(f"Giving up on {src.name} until the file changes", err=True)
                else:
                    click.echo(f"Will retry {src.name}", err=True)
            if once:
                break
            time.sleep(max(0.2, float(interval)))
    except KeyboardInterrupt:
        click.echo("Watch stopped.")


@cli.command("compare")
@click.argument("input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("output_dir", type=click.Path(file_okay=False, path_type=Path))
@click.option("--crop", required=True, help="x,y,w,h")
@click.option("--models", required=True, help="Comma-separated model names")
@click.option("--scale", "-s", type=float, default=4.0, show_default=True)
@click.option("--device", default="auto")
@click.option("--half/--no-half", default=None, help="Half precision (fp16) on NVIDIA GPUs.")
def compare_cmd(
    input: Path,
    output_dir: Path,
    crop: str,
    models: str,
    scale: float,
    device: str,
    half: bool | None,
) -> None:
    """Compare models on a crop region."""
    from .compare import compare_models, make_contact_sheet
    from .schema import CropRect

    x, y, w, h = _parse_crop(crop)
    rect = CropRect(x=x, y=y, w=w, h=h)
    names = [m.strip() for m in models.split(",") if m.strip()]
    results = compare_models(
        input, output_dir, models=names, crop=rect, scale=scale, device=device, half=half
    )
    for r in results:
        status = r["error"] or r["path"]
        click.echo(f"{r['model']}: {r['seconds']}s → {status}")
    sheet = make_contact_sheet(input, results, output_dir / "compare_sheet.png", crop=rect)
    if sheet:
        click.echo(f"Contact sheet: {sheet}")


@cli.command("setup")
@click.option("--model", "-m", default="RealESRGAN_x4plus", show_default=True)
@click.option("--weights-dir", type=click.Path(path_type=Path), default=None)
def setup_cmd(model: str, weights_dir: Path | None) -> None:
    """Download the default model and check GPU support (run once after install)."""
    from .setup_check import gpu_report


    try:
        path = ensure_model(model, weights_dir or DEFAULT_WEIGHTS_DIR)
    except Exception as exc:  # noqa: BLE001
        raise click.ClickException(f"Could not get model {model}: {exc}") from exc
    click.echo(f"Model ready: {path}")
    for line in gpu_report():
        click.echo(line)


@cli.group("models")
def models_group() -> None:
    """Manage built-in and external models."""


@models_group.command("list")
@click.option("--weights-dir", type=click.Path(path_type=Path), default=None)
def models_list(weights_dir: Path | None) -> None:
    wdir = weights_dir or DEFAULT_WEIGHTS_DIR
    catalog = all_models(wdir)
    col_w = max(len(k) for k in catalog) + 2
    for name, meta in catalog.items():
        st = model_status(name, wdir)
        desc = meta.get("description", "")
        click.echo(f"  {name:<{col_w}} [{st}] {desc}")


@models_group.command("add")
@click.argument("name")
@click.argument("url_or_path")
@click.option("--scale", type=int, default=4, show_default=True)
@click.option("--sha256", default=None)
@click.option("--weights-dir", type=click.Path(path_type=Path), default=None)
def models_add(
    name: str,
    url_or_path: str,
    scale: int,
    sha256: str | None,
    weights_dir: Path | None,
) -> None:
    wdir = weights_dir or DEFAULT_WEIGHTS_DIR
    p = Path(url_or_path)
    if p.exists():
        add_external_model(name, path=str(p), scale=scale, sha256=sha256, weights_dir=wdir)
    else:
        add_external_model(name, url=url_or_path, scale=scale, sha256=sha256, weights_dir=wdir)
    click.echo(f"Added external model {name}")


@models_group.command("verify")
@click.argument("name")
@click.option("--weights-dir", type=click.Path(path_type=Path), default=None)
def models_verify(name: str, weights_dir: Path | None) -> None:
    wdir = weights_dir or DEFAULT_WEIGHTS_DIR
    click.echo(f"{name}: {model_status(name, wdir)}")


# Keep bare `tileupscale models` listing for backward compat
@cli.command("models-legacy", hidden=True)
def list_models_legacy() -> None:
    for name, meta in MODELS.items():
        click.echo(f"  {name}  {meta.get('description', '')}")


@cli.command("suggest")
@click.argument("input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--fast", is_flag=True, default=False)
def suggest_cmd(input: Path, fast: bool) -> None:
    """Suggest a model from image statistics."""
    import json

    from .suggest import suggest_model

    click.echo(json.dumps(suggest_model(input, fast=fast), indent=2))


@cli.command("doctor")
@click.option("--json", "as_json", is_flag=True, default=False, help="Machine-readable output")
@click.option("--cpu", is_flag=True, default=False, help="Check the CPU path")
def doctor_cmd(as_json: bool, cpu: bool) -> None:
    """Check this machine: device, memory, disk, models; print advice."""
    import json

    from .system import run_doctor

    rep = run_doctor(device="cpu" if cpu else "auto")
    if as_json:
        click.echo(json.dumps(rep, indent=2))
        return
    for c in rep["checks"]:
        click.echo(f"[{'ok' if c['level'] == 'ok' else '!!'}] {c['name']}: {c['detail']}")
    click.echo(f"Suggested tile size: {rep['recommended_tile']}  (GPU preset: {rep['gpu_preset']})")
    click.echo("All good." if rep["healthy"] else "See the lines marked !! above.")


@cli.group("presets")
def presets_group() -> None:
    """List target and option presets."""


@presets_group.command("gpus")
def presets_gpus_cmd() -> None:
    """Show GPU memory presets (use with --gpu) and which one fits this machine."""
    from .presets import GPU_PRESETS, recommend_gpu_preset

    try:
        from .system import gather_system_info

        info = gather_system_info()
        rec = recommend_gpu_preset(info.vram_total_mb, info.cuda_available)
        found = info.gpu_name or "no CUDA GPU"
    except Exception:  # noqa: BLE001
        rec, found = None, "unknown"
    click.echo(f"{'preset':<7} {'tile':>5}  fp16  device  notes")
    for p in GPU_PRESETS.values():
        mark = "  <- this machine" if rec is not None and p.id == rec.id else ""
        click.echo(f"{p.id:<7} {p.tile:>5}  {'yes' if p.half else 'no ':<4}  {p.device:<6}  {p.note}{mark}")
    click.echo()
    click.echo(f"Detected: {found}. Use e.g. `tileupscale in.png out.png --scale 4 --gpu 6gb`.")


@presets_group.command("list")
def presets_list_cmd() -> None:
    """Print FHD/4K/print targets and Photo 4× options."""
    import json

    from .presets import list_presets

    click.echo(json.dumps(list_presets(), indent=2))


@cli.command("benchmark")
@click.argument("input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--model", "-m", default="RealESRGAN_x4plus", show_default=True)
@click.option("--device", default="cpu", show_default=True)
@click.option("--crop-size", default=64, show_default=True, type=int)
@click.option("--scale", "-s", default=2.0, show_default=True, type=float)
def benchmark_cmd(input: Path, model: str, device: str, crop_size: int, scale: float) -> None:
    """Run a tiny crop timing benchmark (saved under user config)."""
    import json

    from .benchmark import load_benchmark_history, run_benchmark

    entry = run_benchmark(
        input, model=model, device=device, crop_size=crop_size, scale=scale
    )
    click.echo(json.dumps({"last": entry, "history": load_benchmark_history()[-5:]}, indent=2))


@cli.command("serve")
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8787, show_default=True, type=int)
def serve_cmd(host: str, port: int) -> None:
    """Launch the FastAPI web UI and job API.

    Default bind is 127.0.0.1. Non-loopback hosts require UPSCALE_ALLOW_REMOTE=1
    because the job/model APIs are unauthenticated.
    """
    try:
        from .server import run_server
    except ImportError as exc:
        raise click.ClickException(
            "Server extras required: pip install 'tileupscale[server]'"
        ) from exc
    try:
        run_server(host=host, port=port)
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from exc


@cli.command("mcp")
def mcp_cmd() -> None:
    """Run the MCP stdio server for AI agents."""
    try:
        from .mcp_server import run_stdio
    except ImportError as exc:
        raise click.ClickException(
            "MCP extras required: pip install 'tileupscale[mcp]'"
        ) from exc
    run_stdio()


@cli.command("ui")
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=7860, show_default=True, type=int)
@click.option("--share", is_flag=True, default=False)
@click.option(
    "--gradio",
    is_flag=True,
    default=False,
    help="Launch legacy Gradio UI instead of redirecting to `tileupscale serve`.",
)
def ui_cmd(host: str, port: int, share: bool, gradio: bool) -> None:
    """Open the design UI via `tileupscale serve` (Gradio kept behind --gradio)."""
    import ipaddress
    import os

    if not gradio:
        if share:
            raise click.ClickException(
                "`tileupscale ui` no longer uses Gradio share; run `tileupscale serve` "
                "or pass --gradio for the legacy UI."
            )
        # Default port for serve is 8787; keep 7860 only for --gradio compat.
        serve_port = 8787 if port == 7860 else port
        click.echo(
            f"Redirecting to `tileupscale serve --host {host} --port {serve_port}` "
            "(pass --gradio for the legacy Gradio UI).",
            err=True,
        )
        from .server import run_server

        run_server(host=host, port=serve_port)
        return

    click.echo("Note: Gradio UI is deprecated; prefer `tileupscale serve`.", err=True)
    allow_remote = os.environ.get("UPSCALE_ALLOW_REMOTE", "").strip() in (
        "1",
        "true",
        "yes",
    )
    loopback = False
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host in ("localhost",)
    if share and not allow_remote:
        raise click.ClickException(
            "Refusing --share without UPSCALE_ALLOW_REMOTE=1 "
            "(Gradio share exposes an unauthenticated UI)."
        )
    if not loopback and not allow_remote:
        raise click.ClickException(
            f"Refusing to bind non-loopback host {host!r}. "
            "Set UPSCALE_ALLOW_REMOTE=1 to allow."
        )
    try:
        from .web import launch
    except ImportError as exc:
        raise click.ClickException(
            "Gradio required: pip install 'tileupscale[ui]'"
        ) from exc
    click.echo("The Gradio UI is deprecated and will be removed. Use: tileupscale serve", err=True)
    launch(host=host, port=port, share=share)


main = upscale_cmd

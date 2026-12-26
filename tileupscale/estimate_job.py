"""One call that answers "what would this upscale cost?" without running it.

Built on ``planning``, as are ``POST /api/preflight`` and ``POST /api/estimate``, so
the CLI ``--dry-run``, the MCP ``estimate_upscale`` tool and the web UI agree.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import click

from .config import UpscaleConfig


def image_size(path: Path | str) -> tuple[int, int]:
    """Pixel size as displayed (EXIF rotation applied), without decoding the image."""
    from .io_utils import probe_image_size

    return probe_image_size(path)


def target_for_print(
    path: Path | str, print_size: str, dpi: int, crop: tuple[int, int] | None = None
) -> int:
    """Long-edge pixels that fit the image (or its crop) into ``60x90cm`` at ``dpi``."""
    from .estimates import parse_print_size, target_size_for_print

    w, h = image_size(path)
    if crop:
        w, h = min(crop[0], w), min(crop[1], h)
    return target_size_for_print(w, h, *parse_print_size(print_size, dpi))


def estimate_config(cfg: UpscaleConfig) -> dict[str, Any]:
    """Sizes, pass count, resource checks and time range for the job ``cfg`` describes."""
    from .estimates import print_sizes
    from .job_prep import crop_box
    from .models import effective_model
    from .planning import preflight, probe_system, time_estimate

    src = Path(cfg.input)  # type: ignore[arg-type]
    src_w, src_h = image_size(src)
    model = effective_model(cfg)
    system = probe_system(cfg.resolved_device_str(), cfg.resolved_half())
    try:
        x0, y0, x1, y1 = crop_box(cfg, src_w, src_h)
        pre = preflight(
            cfg, src_w, src_h, system=system, disk_path=Path(cfg.output) if cfg.output else None
        )
    except click.UsageError as exc:
        raise ValueError(str(exc)) from exc
    est = time_estimate(
        x1 - x0,
        y1 - y0,
        pre["scale"],
        model=model,
        half=cfg.resolved_half(),
        tile=pre["tile"],
        algorithm=cfg.algorithm,
        filters=cfg.filters,
        draft=cfg.draft,
        system=system,
    )
    out_w, out_h = int(pre["target_w"]), int(pre["target_h"])
    return {
        "input": str(src),
        "input_size": [x1 - x0, y1 - y0],
        "output_size": [out_w, out_h],
        "output_megapixels": round(out_w * out_h / 1_000_000, 2),
        "scale": pre["scale"],
        "model": model,
        "algorithm": cfg.algorithm,
        "passes": pre["passes"],
        "tile": pre["tile"],
        "device": est["device"],
        "seconds_low": est["seconds_low"],
        "seconds_high": est["seconds_high"],
        "calibrated": est["calibrated"],
        "vram_fit": est["vram_fit"],
        "ok": pre["ok"],
        "blocked": pre["blocked"],
        "checks": pre["checks"],
        "print_300dpi_cm": print_sizes(out_w, out_h, dpis=(300,))[0].model_dump(),
    }


def estimate_job(path: Path | str, *, tile: int | None = None, **options: Any) -> dict[str, Any]:
    """``estimate_config`` for a path and any ``UpscaleConfig`` options (scale, model, ...)."""
    return estimate_config(UpscaleConfig(input=Path(path), tile=tile or "auto", **options))


def format_report(r: dict[str, Any]) -> str:
    """Short human-readable summary of ``estimate_job`` output."""
    lo, hi = r["seconds_low"], r["seconds_high"]
    lines = [
        f"{r['input_size'][0]}x{r['input_size'][1]} -> {r['output_size'][0]}x{r['output_size'][1]} "
        f"({r['output_megapixels']} MP, x{r['scale']:.3g}, {r['passes']} pass(es), model {r['model']})",
        f"Time: about {lo:.0f}-{hi:.0f} s on {r['device']}"
        + (" (calibrated from past runs)" if r["calibrated"] else ""),
        f"Resources: {'blocked' if r['blocked'] else 'ok'}",
    ]
    if not r["calibrated"]:
        lines.insert(
            2,
            "Rough estimate: no earlier run on this machine yet; it sharpens after one real upscale.",
        )
    lines += [f"  {c['name']}: {c['status']} {c['detail']}".rstrip() for c in r["checks"]]
    return "\n".join(lines)

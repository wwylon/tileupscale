"""One call that answers "what would this upscale cost?" without running it.

Reuses the logic behind ``POST /api/preflight`` (sizes, resource checks) and
``POST /api/estimate`` (time range), so the CLI ``--dry-run --json`` flag, the
MCP ``estimate_upscale`` tool and the web UI agree.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def image_size(path: Path | str) -> tuple[int, int]:
    """Pixel size of an image without decoding it fully."""
    from PIL import Image

    with Image.open(path) as im:
        return int(im.size[0]), int(im.size[1])


def estimate_job(
    path: Path | str,
    *,
    scale: float | None = None,
    target_size: int | None = None,
    width: int | None = None,
    height: int | None = None,
    model: str = "RealESRGAN_x4plus",
    device: str = "auto",
    half: bool = False,
    tile: int | None = None,
    algorithm: str | None = None,
) -> dict[str, Any]:
    """Return sizes, pass count, resource check, time range and a model hint."""
    from fastapi import HTTPException

    from .api.media_routes import (
        EstimateBody,
        PreflightBody,
        api_estimate,
        api_preflight,
    )
    from .estimates import print_sizes
    from .geometry import compute_passes

    src = Path(path)
    src_w, src_h = image_size(src)
    try:
        pre = api_preflight(
            PreflightBody(
                src_w=src_w,
                src_h=src_h,
                scale=scale,
                target_size=target_size,
                width=width,
                height=height,
                model=model,
                device=device,
                half=half,
                tile=tile,
                algorithm=algorithm,
            )
        )
    except HTTPException as exc:
        raise ValueError(str(exc.detail)) from exc
    est = api_estimate(
        EstimateBody(
            src_w=src_w,
            src_h=src_h,
            scale=pre["scale"],
            model=model,
            device=device,
            half=half,
            tile=tile,
            algorithm=algorithm,
        )
    )
    out_w, out_h = int(pre["target_w"]), int(pre["target_h"])
    result: dict[str, Any] = {
        "input": str(src),
        "input_size": [src_w, src_h],
        "output_size": [out_w, out_h],
        "output_megapixels": round(out_w * out_h / 1_000_000, 2),
        "scale": pre["scale"],
        "model": model,
        "algorithm": algorithm,
        "passes": 0 if algorithm else compute_passes(pre["scale"], pre["model_scale"]),
        "tile": pre["tile"],
        "device": est["device"],
        "seconds_low": est["seconds_low"],
        "seconds_high": est["seconds_high"],
        "calibrated": est["calibrated"],
        "vram_fit": est["vram_fit"],
        "ok": pre["ok"],
        "blocked": pre["blocked"],
        "checks": pre["checks"],
        "print_300dpi_cm": [
            p.model_dump() if hasattr(p, "model_dump") else p
            for p in print_sizes(out_w, out_h, dpis=(300,))
        ][0],
    }
    return result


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

"""Read-only facts about one image: size, print sizes, suggested model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .estimates import megapixels, print_sizes
from .geometry import MAX_OUTPUT_PIXELS

_BITS = {"1": 1, "L": 8, "P": 8, "RGB": 8, "RGBA": 8, "LA": 8, "CMYK": 8, "I;16": 16, "I": 32, "F": 32}


def _file_facts(path: Path) -> dict[str, Any]:
    from PIL import Image

    with Image.open(path) as im:
        w, h = int(im.size[0]), int(im.size[1])
        dpi = im.info.get("dpi")
        facts: dict[str, Any] = {
            "width": w,
            "height": h,
            "format": (im.format or path.suffix.lstrip(".")).lower(),
            "mode": im.mode,
            "has_alpha": im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info,
            "bit_depth": _BITS.get(im.mode, 8),
            "dpi_tag": [round(float(dpi[0])), round(float(dpi[1]))] if dpi else None,
        }
    return facts


def _recommendation(facts: dict[str, Any], suggestion: dict[str, Any], max_scale: float) -> str:
    kind = suggestion.get("kind", "photo")
    model = suggestion.get("model", "RealESRGAN_x4plus")
    if max_scale < 2:
        return (
            f"Already {facts['width']}x{facts['height']}; the 200 megapixel output limit "
            f"leaves at most {max_scale:.1f}x. Check the size you really need."
        )
    return (
        f"Looks like a {kind} image; use {model}. The 200 megapixel output limit allows up to "
        f"{max_scale:.1f}x. Run estimate_upscale for time and memory before a large job."
    )


def inspect_image_report(path: Path | str) -> dict[str, Any]:
    """Return size, print table and a model suggestion. Nothing is written."""
    from .suggest import suggest_model

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"No such image file: {p}")
    facts = _file_facts(p)
    w, h = facts["width"], facts["height"]
    px = w * h
    max_scale = (MAX_OUTPUT_PIXELS / px) ** 0.5 if px else 0.0
    sizes = print_sizes(w, h)
    at300 = next(s for s in sizes if s.dpi == 300)
    x4 = print_sizes(w * 4, h * 4)
    x4_300 = next(s for s in x4 if s.dpi == 300)
    suggestion = suggest_model(p)
    return {
        **facts,
        "megapixels": round(megapixels(w, h), 2),
        "file_size_bytes": p.stat().st_size,
        "print_sizes": [s.model_dump() for s in sizes],
        "print_at_300dpi_cm": [at300.width_cm, at300.height_cm],
        "print_at_300dpi_after_4x_cm": [x4_300.width_cm, x4_300.height_cm],
        "max_scale_within_budget": round(max_scale, 2),
        "suggested_model": suggestion["model"],
        "image_kind": suggestion["kind"],
        "reason": suggestion["reason"],
        "recommendation": _recommendation(facts, suggestion, max_scale),
    }

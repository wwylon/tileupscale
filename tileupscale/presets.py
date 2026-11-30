"""Named target and option presets for CLI / API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TargetPreset:
    id: str
    label: str
    target_size: int | None = None
    description: str = ""
    width: int | None = None
    height: int | None = None


@dataclass(frozen=True)
class OptionPreset:
    id: str
    label: str
    settings: dict[str, Any]
    description: str = ""


TARGET_PRESETS: dict[str, TargetPreset] = {
    "fhd": TargetPreset("fhd", "Full HD long edge", 1920, "1080p-class width/height cap"),
    "4k": TargetPreset("4k", "4K UHD long edge", 3840, "Consumer 4K display target"),
    "print": TargetPreset("print", "Large print long edge", 6000, "Poster / print export"),
    # ISO A4 210×297 mm and A3 297×420 mm at 300 DPI, rounded to whole pixels.
    "a4_300": TargetPreset(
        "a4_300",
        "A4 at 300 DPI",
        description="ISO A4 portrait, 210×297 mm at 300 DPI",
        width=2480,
        height=3508,
    ),
    "a3_300": TargetPreset(
        "a3_300",
        "A3 at 300 DPI",
        description="ISO A3 portrait, 297×420 mm at 300 DPI",
        width=3508,
        height=4961,
    ),
    "social_square": TargetPreset(
        "social_square",
        "Social square",
        description="Square post",
        width=1080,
        height=1080,
    ),
    "social_link": TargetPreset(
        "social_link",
        "Social link preview",
        description="Open Graph / link card",
        width=1200,
        height=630,
    ),
}

OPTION_PRESETS: dict[str, OptionPreset] = {
    "photo_4x": OptionPreset(
        "photo_4x",
        "Photo 4×",
        {
            "scale": 4.0,
            "model": "RealESRGAN_x4plus",
            "denoise": 0.4,
            "device": "auto",
        },
        "General photography at 4×",
    ),
    "art_4x": OptionPreset(
        "art_4x",
        "Art / anime 4×",
        {"scale": 4.0, "model": "RealESRGAN_x4plus_anime_6B", "device": "auto"},
    ),
    "fast_4x": OptionPreset(
        "fast_4x",
        "Fast 4× (SPAN)",
        {"scale": 4.0, "model": "4x-spanx4-ch48", "fast": True, "device": "auto"},
    ),
}


def _target_settings(preset: TargetPreset) -> dict[str, Any]:
    settings: dict[str, Any] = {}
    if preset.target_size is not None:
        settings["target_size"] = preset.target_size
    if preset.width is not None:
        settings["width"] = preset.width
    if preset.height is not None:
        settings["height"] = preset.height
    return settings


def list_presets() -> dict[str, Any]:
    return {
        "targets": [
            {
                "id": p.id,
                "label": p.label,
                "description": p.description,
                **_target_settings(p),
            }
            for p in TARGET_PRESETS.values()
        ],
        "options": [
            {"id": p.id, "label": p.label, "settings": p.settings, "description": p.description}
            for p in OPTION_PRESETS.values()
        ],
        "gpus": [
            {
                "id": p.id,
                "label": p.label,
                "vram_gb": p.vram_gb,
                "settings": p.settings(),
                "description": p.note,
            }
            for p in GPU_PRESETS.values()
        ],
    }


def resolve_target_preset(preset_id: str) -> TargetPreset:
    key = preset_id.lower()
    if key not in TARGET_PRESETS:
        raise KeyError(f"Unknown target preset: {preset_id}")
    return TARGET_PRESETS[key]


def resolve_option_preset(preset_id: str) -> OptionPreset:
    key = preset_id.lower()
    if key not in OPTION_PRESETS:
        raise KeyError(f"Unknown option preset: {preset_id}")
    return OPTION_PRESETS[key]


# ── GPU memory presets ───────────────────────────────────────────────────────
# Tile size per card, sized like models.auto_tile_size (fp16 ≈ 7000 B/px of tile,
# 70 % headroom) after ~0.75 GB for the CUDA context + weights, rounded down to a
# multiple of 64 and capped at 2048 (beyond that, per-tile overhead is already
# negligible). Feather-blended overlap keeps any tile size seam-free, so a smaller
# tile only costs speed, never quality. Heavy models (HAT) need more memory per
# pixel: if one runs out of memory, pick the next preset down.

GPU_TILE_CAP = 2048
CPU_NOTE = (
    "No GPU needed: runs on the CPU, just much slower "
    "(minutes per image instead of seconds). Try the fast SPAN model."
)


@dataclass(frozen=True)
class GpuPreset:
    id: str
    label: str
    vram_gb: float | None  # None = CPU
    tile: int
    half: bool
    device: str
    overlap: int = 32
    note: str = ""

    def settings(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "tile": self.tile,
            "half": self.half,
            "overlap": self.overlap,
        }


def gpu_tile_for(vram_gb: float) -> int:
    """Tile edge (px) that fits a card with ``vram_gb`` total memory at fp16."""
    import math

    usable = max(0.25, vram_gb - 0.75) * 0.70 * 1024**3
    tile = int(math.sqrt(usable / 7000)) // 64 * 64
    return max(128, min(tile, GPU_TILE_CAP))


def _gpu(vram_gb: float, note: str = "") -> GpuPreset:
    gb = f"{vram_gb:g}"
    return GpuPreset(
        id=f"{gb}gb",
        label=f"{gb} GB GPU",
        vram_gb=vram_gb,
        tile=gpu_tile_for(vram_gb),
        half=True,
        device="cuda",
        note=note,
    )


MPS_NOTE = (
    "Apple Silicon (MPS): moderate tiles (512) and FP16 usually beat huge tiles "
    "because of Metal shader memory limits on unified memory."
)

GPU_PRESETS: dict[str, GpuPreset] = {
    p.id: p
    for p in (
        GpuPreset("cpu", "No GPU (CPU)", None, 256, False, "cpu", note=CPU_NOTE),
        GpuPreset(
            "mps",
            "Apple Silicon (MPS)",
            None,
            512,
            True,
            "mps",
            note=MPS_NOTE,
        ),
        _gpu(2, "Entry laptop GPUs. Works; the fast SPAN model is the comfortable choice."),
        _gpu(3),
        _gpu(4, "GTX 1650 class."),
        _gpu(6, "RTX 2060 / 3060 Laptop class."),
        _gpu(8, "RTX 3060 Ti / 4060 class."),
        _gpu(10),
        _gpu(12, "RTX 3060 12 GB / 4070 class."),
        _gpu(16, "RTX 4080 / A4000 class."),
        _gpu(24, "RTX 3090 / 4090 class."),
        _gpu(32),
        _gpu(48, "RTX A6000 / L40 class."),
        _gpu(80, "A100 / H100 80 GB. Same tile as 48 GB; the spare memory is headroom for heavy models."),
    )
}


def resolve_gpu_preset(preset_id: str) -> GpuPreset:
    key = preset_id.lower().replace(" ", "")
    if key.isdigit():
        key += "gb"
    if key not in GPU_PRESETS:
        raise KeyError(
            f"Unknown GPU preset: {preset_id}. Choose one of: {', '.join(GPU_PRESETS)}"
        )
    return GPU_PRESETS[key]


def recommend_gpu_preset(vram_total_mb: int | None, cuda: bool) -> GpuPreset:
    """Largest preset that fits the detected card (CPU when there is no CUDA)."""
    if not cuda or not vram_total_mb:
        return GPU_PRESETS["cpu"]
    total_gb = vram_total_mb / 1024
    fits = [p for p in GPU_PRESETS.values() if p.vram_gb is not None and p.vram_gb <= total_gb + 0.25]
    return fits[-1] if fits else GPU_PRESETS["2gb"]

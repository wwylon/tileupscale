"""Shared configuration for CLI and web UI."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .models import DEFAULT_WEIGHTS_DIR
from .pipeline import DEFAULT_DISK_INTERMEDIATE_THRESHOLD
from .schema import FilterSettings, NamePattern, VectorizeSettings


@dataclass
class UpscaleConfig:
    input: Path | None = None
    output: Path | None = None
    scale: float | None = None
    target_size: int | None = None
    width: int | None = None
    height: int | None = None
    model: str = "RealESRGAN_x4plus"
    algorithm: str | None = None
    tile: str | int = "auto"
    overlap: int = 32
    device: str = "auto"
    cpu: bool = False
    # None = automatic: on for RTX cards with the models in models.HALF_BY_DEFAULT
    half: bool | None = None
    weights_dir: Path | None = None
    tiff_compression: str = "lzw"
    quiet: bool = False
    fast: bool = False
    sr_alpha: bool = False
    disk_intermediate_threshold: int = DEFAULT_DISK_INTERMEDIATE_THRESHOLD
    # Phase 1+
    crop: tuple[int, int, int, int] | None = None
    strength: float = 1.0
    denoise: float | None = None
    blend_model: str | None = None
    blend: float = 0.5
    format: str = "auto"
    quality: int = 90
    image_meta: object | None = None  # io_utils.ImageMeta, set by engine on load
    filters: FilterSettings = field(default_factory=FilterSettings)
    vectorize: VectorizeSettings = field(default_factory=VectorizeSettings)
    name_pattern: NamePattern | None = None
    job_dir: Path | None = None
    resume_from_checkpoint: bool = False
    mid_pass_previews: bool = True
    cancel_event: object | None = None
    pause_event: object | None = None
    # 8 | 16 | "auto" (follow 16-bit inputs → uint16 TIFF/PNG out)
    bit_depth: int | str = 8
    # Optional side export: "dzi" | "xyz" tile pyramid next to the output
    export_tiles: str | None = None
    # Micro-batch tiles within a strip (VRAM-sensitive; OOM halves automatically)
    batch_size: int = 1
    # One model pass, then Lanczos
    draft: bool = False
    # DPI written into the result (print size jobs); None keeps the source's
    output_dpi: int | None = None
    # Copy EXIF and the source file's date to the result
    keep_metadata: bool = False
    # Allow the result to replace its own input file (CLI: --on-exists overwrite).
    replace_input: bool = False
    # Also write a browser preview (long edge <= 4096) here, from pixels in memory
    preview_path: Path | None = None

    def resolved_weights_dir(self) -> Path:
        return self.weights_dir or DEFAULT_WEIGHTS_DIR

    def resolved_device_str(self) -> str:
        return "cpu" if self.cpu else self.device

    def resolved_half(self) -> bool:
        from .models import effective_model, use_half

        blended = bool(self.blend_model) and 0.0 < self.blend < 1.0
        if self.half is None and (self.algorithm or blended):
            return False
        return use_half(self.half, self.resolved_device_str(), effective_model(self))

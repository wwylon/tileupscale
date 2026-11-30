"""Single front-door from JobSettings / dicts → UpscaleConfig (C-001)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import UpscaleConfig
from .pipeline import DEFAULT_DISK_INTERMEDIATE_THRESHOLD
from .schema import FilterSettings, JobSettings, NamePattern, VectorizeSettings


def _as_job_settings(settings: JobSettings | dict | None) -> JobSettings:
    if settings is None:
        return JobSettings()
    if isinstance(settings, JobSettings):
        return settings
    return JobSettings.model_validate(settings)


def resolve_job(
    settings: JobSettings | dict | None = None,
    *,
    input: Path | str | None = None,
    output: Path | str | None = None,
    quiet: bool | None = None,
    job_dir: Path | str | None = None,
    cancel_event: Any = None,
    pause_event: Any = None,
    resume_from_checkpoint: bool = False,
    allow_client_weights_dir: bool = True,
    bit_depth: int | str | None = None,
    export_tiles: str | None = None,
    batch_size: int | None = None,
    cpu: bool | None = None,
    **extras: Any,
) -> UpscaleConfig:
    """Validate wire settings and produce a runtime ``UpscaleConfig``.

    ``extras`` may override UpscaleConfig fields after mapping (CLI kwargs).
    API callers should pass ``allow_client_weights_dir=False``.
    """
    js = _as_job_settings(settings)
    device = js.device
    use_cpu = bool(cpu) if cpu is not None else device == "cpu"
    weights: Path | None = None
    if allow_client_weights_dir and js.weights_dir:
        weights = Path(js.weights_dir)

    disk_thr = (
        js.disk_intermediate_threshold
        if js.disk_intermediate_threshold is not None
        else DEFAULT_DISK_INTERMEDIATE_THRESHOLD
    )
    crop_tuple = js.crop.as_tuple() if js.crop else None
    jd = Path(job_dir) if job_dir is not None else (
        Path(js.job_dir) if js.job_dir else None
    )

    cfg = UpscaleConfig(
        input=Path(input) if input is not None else None,
        output=Path(output) if output is not None else None,
        scale=js.scale,
        target_size=js.target_size,
        width=js.width,
        height=js.height,
        model=js.model,
        algorithm=js.algorithm,
        tile=js.tile,
        overlap=js.overlap,
        device=device,
        cpu=use_cpu,
        half=js.half,
        weights_dir=weights,
        tiff_compression=js.tiff_compression,
        quiet=bool(js.quiet if quiet is None else quiet),
        fast=js.fast,
        sr_alpha=js.sr_alpha,
        disk_intermediate_threshold=disk_thr,
        crop=crop_tuple,
        strength=js.strength,
        denoise=js.denoise,
        blend_model=js.blend_model,
        blend=js.blend,
        format=js.format,
        quality=js.quality,
        filters=js.filters if isinstance(js.filters, FilterSettings) else FilterSettings.model_validate(js.filters),
        vectorize=(
            js.vectorize
            if isinstance(js.vectorize, VectorizeSettings)
            else VectorizeSettings.model_validate(js.vectorize)
        ),
        name_pattern=(
            js.name_pattern
            if js.name_pattern is None or isinstance(js.name_pattern, NamePattern)
            else NamePattern.model_validate(js.name_pattern)
        ),
        job_dir=jd,
        resume_from_checkpoint=resume_from_checkpoint,
        mid_pass_previews=js.mid_pass_previews,
        cancel_event=cancel_event,
        pause_event=pause_event,
        bit_depth=8 if bit_depth is None else bit_depth,
        export_tiles=export_tiles,
        batch_size=1 if batch_size is None else int(batch_size),
    )
    for key, val in extras.items():
        if hasattr(cfg, key):
            setattr(cfg, key, val)
    return cfg

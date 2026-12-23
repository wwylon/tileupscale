"""Single front-door from JobSettings / dicts → UpscaleConfig (C-001)."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any

from .config import UpscaleConfig
from .pipeline import DEFAULT_DISK_INTERMEDIATE_THRESHOLD
from .schema import JobSettings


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
    # Fields with the same name in both classes are copied; the rest is mapped below.
    names = {f.name for f in fields(UpscaleConfig)} & set(JobSettings.model_fields)
    cfg = UpscaleConfig(**{name: getattr(js, name) for name in names})
    cfg.input = Path(input) if input is not None else None
    cfg.output = Path(output) if output is not None else None
    cfg.cpu = bool(cpu) if cpu is not None else js.device == "cpu"
    cfg.weights_dir = (
        Path(js.weights_dir) if allow_client_weights_dir and js.weights_dir else None
    )
    cfg.crop = js.crop.as_tuple() if js.crop else None
    if js.print_size and input is not None:
        from .estimate_job import target_for_print

        crop = (js.crop.w, js.crop.h) if js.crop else None
        cfg.target_size = target_for_print(input, js.print_size, js.print_dpi, crop)
        cfg.output_dpi = js.print_dpi
    if js.disk_intermediate_threshold is None:
        cfg.disk_intermediate_threshold = DEFAULT_DISK_INTERMEDIATE_THRESHOLD
    folder = job_dir if job_dir is not None else js.job_dir
    cfg.job_dir = Path(folder) if folder else None
    if quiet is not None:
        cfg.quiet = bool(quiet)
    cfg.resume_from_checkpoint = resume_from_checkpoint
    cfg.cancel_event = cancel_event
    cfg.pause_event = pause_event
    if bit_depth is not None:
        cfg.bit_depth = bit_depth
    if export_tiles is not None:
        cfg.export_tiles = export_tiles
    if batch_size is not None:
        cfg.batch_size = int(batch_size)
    for key, val in extras.items():
        if hasattr(cfg, key):
            setattr(cfg, key, val)
    return cfg

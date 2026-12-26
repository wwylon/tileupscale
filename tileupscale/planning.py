"""What a job will need: size, passes, memory, disk and time. Used by the CLI, MCP and web API."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import UpscaleConfig
from .estimates import (
    estimate_time_seconds,
    model_fits_vram,
    resource_check,
    work_memory_mb,
)
from .filters import estimate_time_factor
from .geometry import planned_passes
from .schema import FilterSettings, ResourceRow, ResourceStatus, SystemInfo


def model_facts(name: str) -> dict[str, Any]:
    """Registry facts a plan needs: installed, size in bytes, native scale."""
    from .models import DEFAULT_WEIGHTS_DIR, all_models, model_status, registry_scale, weights_path

    meta = all_models().get(name) or {}
    size = meta.get("size_bytes")
    if size is None and meta:
        path = weights_path(name, meta, DEFAULT_WEIGHTS_DIR)
        size = path.stat().st_size if path.is_file() else None
    return {
        "ready": model_status(name) == "installed",
        "bytes": size,
        "scale": int(meta.get("scale") or registry_scale(name) or 4),
    }


def probe_system(device: str, half: bool) -> SystemInfo:
    from .system import gather_system_info

    return gather_system_info(device=device, fp16=half)


def preflight(
    cfg: UpscaleConfig,
    src_w: int,
    src_h: int,
    *,
    system: SystemInfo | None = None,
    disk_path: Path | None = None,
    keeps_pass_files: bool = False,
) -> dict[str, Any]:
    """Sizes and resource checks for ``cfg`` on a ``src_w`` x ``src_h`` image.

    ``keeps_pass_files``: web jobs store every pass on disk so they can resume.
    Raises ``click.UsageError`` for impossible sizes.
    """
    from .io_utils import check_output_format
    from .job_prep import crop_box, resolve_scale_and_targets
    from .models import effective_model

    if cfg.scale is None and cfg.target_size is None and (cfg.width is None or cfg.height is None):
        cfg.scale = 4.0
    x0, y0, x1, y1 = crop_box(cfg, src_w, src_h)
    w, h = x1 - x0, y1 - y0
    scale, out_w, out_h = resolve_scale_and_targets(cfg, w, h)
    facts = model_facts(effective_model(cfg))
    half = cfg.resolved_half()
    system = system or probe_system(cfg.resolved_device_str(), half)
    tile = cfg.tile if isinstance(cfg.tile, int) else int(system.auto_tile or 512)
    passes = 0 if cfg.algorithm else planned_passes(scale, facts["scale"], draft=cfg.draft)
    ram_mb, pass_files_mb = work_memory_mb(
        w, h, out_w, out_h, passes=passes, model_scale=facts["scale"], tile=tile,
        overlap=cfg.overlap, sample_bytes=1 if str(cfg.bit_depth) == "8" else 4,
        file_backed=keeps_pass_files,
    )
    check = resource_check(
        out_w=out_w,
        out_h=out_h,
        tile=tile,
        fp16=half,
        model_bytes=None if cfg.algorithm else facts["bytes"],
        vram_free_mb=None if cfg.algorithm else system.vram_free_mb,
        ram_available_mb=system.ram_available_mb,
        disk_free_mb=_free_mb(disk_path) if disk_path else system.disk_free_mb,
        model_ready=facts["ready"] or cfg.algorithm is not None,
        ram_needed_mb=ram_mb,
        pass_files_mb=pass_files_mb,
    )
    if str(cfg.bit_depth) != "16":
        try:
            check_output_format(cfg.format, out_w, out_h)
        except ValueError as exc:
            check.blocked = True
            check.rows.append(
                ResourceRow(
                    name="Format",
                    status=ResourceStatus.not_enough,
                    detail=str(exc),
                    advice="Choose TIFF or PNG",
                )
            )
    return {
        "ok": not check.blocked,
        "blocked": check.blocked,
        "scale": scale,
        "target_w": out_w,
        "target_h": out_h,
        "tile": tile,
        "model_scale": facts["scale"],
        "passes": passes,
        "checks": [r.model_dump(mode="json") for r in check.rows],
    }


def _free_mb(path: Path) -> int | None:
    import shutil

    for folder in (path, *path.parents):
        if folder.is_dir():
            return int(shutil.disk_usage(folder).free // (1024 * 1024))
    return None


def time_estimate(
    src_w: int,
    src_h: int,
    scale: float,
    *,
    model: str = "RealESRGAN_x4plus",
    device: str = "auto",
    half: bool | None = None,
    tile: int | None = None,
    algorithm: str | None = None,
    filters: FilterSettings | None = None,
    draft: bool = False,
    model_ready: bool | None = None,
    measured_mp_s: float | None = None,
    system: SystemInfo | None = None,
) -> dict[str, Any]:
    """Honest time range; prefers speeds learned from past jobs on this machine."""
    from .models import use_half
    from .speed_stats import lookup_measured_mp_s, normalize_device, work_megapixels

    half = bool(half) if algorithm else use_half(half, device, model)
    facts = model_facts(model)
    ready = facts["ready"] if model_ready is None else model_ready
    factor = estimate_time_factor(filters or FilterSettings())
    system = system or probe_system(device, half)
    dev = normalize_device(system.device or device)
    work_mp = work_megapixels(
        src_w, src_h, scale, model_scale=facts["scale"], algorithm=algorithm, draft=draft
    )
    calibrated = bool(measured_mp_s and measured_mp_s > 0)
    samples, stats_key = 0, None
    if measured_mp_s is None:
        hit = lookup_measured_mp_s(
            model=model, device=dev, half=half, algorithm=algorithm, work_mp=work_mp
        )
        if hit is not None:
            measured_mp_s, calibrated = float(hit["mp_s"]), True
            samples, stats_key = int(hit["n"]), hit.get("key")
    low, high = estimate_time_seconds(
        src_w,
        src_h,
        scale,
        model=model,
        device=dev,
        model_scale=facts["scale"],
        model_ready=bool(ready),
        model_bytes=facts["bytes"],
        filter_factor=factor,
        measured_mp_s=measured_mp_s,
        algorithm=algorithm,
        calibrated=calibrated,
        draft=draft,
    )
    tile = int(tile or system.auto_tile or 512)
    return {
        "seconds_low": low,
        "seconds_high": high,
        "seconds": round((low + high) / 2, 1),
        "model_ready": bool(ready),
        "filter_factor": factor,
        "vram_fit": model_fits_vram(facts["bytes"], system.vram_free_mb, tile=tile, fp16=half),
        "vram_free_mb": system.vram_free_mb,
        "tile": tile,
        "calibrated": calibrated,
        "samples": samples,
        "mp_s": measured_mp_s,
        "device": dev,
        "work_mp": round(work_mp, 4),
        "stats_key": stats_key,
    }

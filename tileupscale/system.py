"""Device / RAM / disk probes for preflight resource checks."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .models import DEFAULT_WEIGHTS_DIR
from .schema import SystemInfo


def gather_system_info(
    *,
    device: str = "auto",
    fp16: bool = False,
    weights_dir: Path | None = None,
) -> SystemInfo:
    cuda = False
    mps = False
    gpu_name = None
    vram_total = vram_free = None
    auto_tile = 256
    resolved = "cpu"

    try:
        import torch

        from .models import auto_tile_size, resolve_device

        dev = resolve_device(device)
        resolved = str(dev)
        cuda = torch.cuda.is_available()
        mps = bool(
            getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        )
        if getattr(dev, "type", None) == "cuda":
            try:
                gpu_name = torch.cuda.get_device_name(dev)
                free_b, total_b = torch.cuda.mem_get_info(dev)
                vram_total = int(total_b // (1024 * 1024))
                vram_free = int(free_b // (1024 * 1024))
            except (AssertionError, RuntimeError):
                # CUDA reported but no usable device (e.g. CUDA_VISIBLE_DEVICES empty).
                gpu_name = vram_total = vram_free = None
        auto_tile = auto_tile_size(dev, fp16)
    except ImportError:
        # Slim / ONNX desktop — report ORT providers instead of Torch
        try:
            import onnxruntime as ort

            providers = ort.get_available_providers()
            if "DmlExecutionProvider" in providers:
                resolved = "onnx/directml"
                gpu_name = "DirectML"
            elif "CUDAExecutionProvider" in providers:
                resolved = "onnx/cuda"
                gpu_name = "CUDA (ORT)"
            else:
                resolved = "onnx/cpu"
        except ImportError:
            resolved = "cpu"

    ram_total = ram_avail = None
    try:
        import psutil  # optional

        vm = psutil.virtual_memory()
        ram_total = int(vm.total // (1024 * 1024))
        ram_avail = int(vm.available // (1024 * 1024))
    except ImportError:
        ram_avail = None

    disk_free = None
    root = weights_dir or Path(os.environ.get("UPSCALE_MODELS_DIR", DEFAULT_WEIGHTS_DIR))
    try:
        usage = os.statvfs(str(root)) if hasattr(os, "statvfs") else None
        if usage is not None:
            disk_free = int(usage.f_bavail * usage.f_frsize // (1024 * 1024))
        else:
            import shutil

            disk_free = int(shutil.disk_usage(str(Path(root).anchor or ".")).free // (1024 * 1024))
    except OSError:
        disk_free = None

    try:
        from .backends import resolve_backend

        backend = resolve_backend()
    except Exception:  # noqa: BLE001
        backend = "torch"

    return SystemInfo(
        device=resolved,
        cuda_available=cuda,
        mps_available=mps,
        gpu_name=gpu_name,
        vram_total_mb=vram_total,
        vram_free_mb=vram_free,
        ram_total_mb=ram_total,
        ram_available_mb=ram_avail,
        disk_free_mb=disk_free,
        auto_tile=auto_tile,
        models_dir=str(root),
        backend=backend,
    )


def doctor_report(
    info: SystemInfo, installed_models: list[str] | None = None
) -> dict[str, Any]:
    """Plain-language health report built from ``SystemInfo`` (no probing of its own)."""
    from .presets import recommend_gpu_preset

    models = installed_models or []
    gpu = info.cuda_available or info.mps_available or info.device.startswith("onnx/") and (
        info.device != "onnx/cpu"
    )
    checks: list[dict[str, str]] = []

    def add(name: str, ok: bool, ok_text: str, warn_text: str) -> None:
        checks.append({"name": name, "level": "ok" if ok else "warn", "detail": ok_text if ok else warn_text})

    add(
        "device",
        bool(gpu),
        f"{info.gpu_name or info.device} ({info.backend} backend)",
        f"No GPU found ({info.device}, {info.backend} backend). Expect minutes per image; "
        "use --fast (SPAN model).",
    )
    if info.vram_total_mb:
        free = info.vram_free_mb or 0
        add(
            "gpu memory",
            free >= 0.5 * info.vram_total_mb,
            f"{free} of {info.vram_total_mb} MB free",
            f"Only {free} of {info.vram_total_mb} MB GPU memory is free. Close other programs "
            "that use the GPU or choose a smaller --tile.",
        )
    if info.ram_available_mb is not None:
        add(
            "memory",
            info.ram_available_mb >= 4096,
            f"{info.ram_available_mb} MB RAM available",
            f"Only {info.ram_available_mb} MB RAM available; large images spill to disk and run slower.",
        )
    if info.disk_free_mb is not None:
        add(
            "disk",
            info.disk_free_mb >= 10_000,
            f"{info.disk_free_mb} MB free on the model drive",
            f"Only {info.disk_free_mb} MB free. A 16K result needs several GB.",
        )
    add(
        "models",
        bool(models),
        f"{len(models)} installed: {', '.join(models[:6])}{' ...' if len(models) > 6 else ''}",
        "No model downloaded yet. The first upscale downloads the default one (internet needed).",
    )
    preset = recommend_gpu_preset(info.vram_total_mb, info.cuda_available)
    advice = [c["detail"] for c in checks if c["level"] == "warn"]
    return {
        "status": "ok",
        "healthy": not advice,
        "device": info.device,
        "backend": info.backend,
        "gpu_name": info.gpu_name,
        "recommended_tile": info.auto_tile,
        "gpu_preset": preset.id,
        "models_dir": info.models_dir,
        "system": info.model_dump(),
        "installed_models": models,
        "checks": checks,
        "advice": advice,
    }


def run_doctor(*, device: str = "auto", half: bool = False) -> dict[str, Any]:
    """Probe this machine and return ``doctor_report``."""
    from .models import all_models, model_status

    info = gather_system_info(device=device, fp16=half)
    wdir = Path(info.models_dir) if info.models_dir else DEFAULT_WEIGHTS_DIR
    try:
        names = sorted(n for n in all_models(wdir) if model_status(n, wdir) == "installed")
    except Exception:  # noqa: BLE001
        names = []
    return doctor_report(info, names)

"""Limits of the public demo. No heavy imports, so tests can load it directly."""

from __future__ import annotations

import re

MAX_PIXELS = 2048 * 2048  # input; larger images are refused, never shrunk
MAX_OUTPUT_EDGE = 8192
MAX_SCALE = 8
GPU_SECONDS = 60

# The example shown on a first visit; keep SAMPLE_ID in step with demo.js.
SAMPLE_ID = "e" * 32
SAMPLE_URL = "https://tileupscale.dev/img/x8-a-src.webp"
SAMPLE_EDGE = 96

MODELS = (
    "4x-spanx4-ch48",
    "RealESRGAN_x4plus",
    "RealESRGAN_x4plus_anime_6B",
    "realesr-general-wdn-x4v3",  # "Old or compressed picture" in the simple view
)

# The local app's privacy line is not true online.
TEXT_OVERRIDES = {
    "en": "Online demo: your picture is uploaded to Hugging Face to be processed. "
    "Install tileupscale to keep pictures on your own computer.",
    "pl": "Wersja online: obraz jest wysyłany na serwery Hugging Face. "
    "Zainstaluj tileupscale, aby obrazy zostały na Twoim komputerze.",
}
ALGORITHMS = ("nearest", "bilinear", "bicubic", "lanczos2", "lanczos3", "texture_residual")
FORMATS = ("auto", "png", "jpeg", "webp", "tiff")

_PASS_THROUGH = (
    "scale",
    "target_size",
    "width",
    "height",
    "overlap",
    "half",
    "quality",
    "tiff_compression",
    "crop",
    "strength",
    "denoise",
    "sr_alpha",
)

_LOCAL = "Install tileupscale on your own computer to use it: pip install tileupscale"

_ALLOWED = (
    ("GET", r"/api/(system|models|algorithms|presets|about|license|updates|help)"),
    ("GET", r"/api/(help|locales)/[\w.-]+"),
    ("POST", r"/api/(estimate|suggest|decode-preview|preflight|presets/apply|jobs)"),
    ("GET", r"/api/jobs/interrupted"),
    ("GET", r"/api/jobs/[0-9a-f]{32}(/(events|result|preview|display|quality|passes/\d+))?"),
    ("POST", r"/api/jobs/[0-9a-f]{32}/cancel"),
)

_REASONS = (
    (r"/api/models", "Adding or downloading models is switched off in the online demo."),
    (r"/api/compare", "Model comparison needs more GPU time than the online demo has."),
    (r"/api/zip", "ZIP download of many results is switched off in the online demo."),
    (r"/api/benchmark", "The benchmark measures your own hardware."),
    (r"/api/jobs/.*(pause|resume)", "Pause and resume are switched off in the online demo."),
)


def allowed(method: str, path: str) -> bool:
    if method in ("HEAD", "OPTIONS"):
        method = "GET"
    return any(m == method and re.fullmatch(p, path) for m, p in _ALLOWED)


def blocked_reason(path: str) -> str:
    for pattern, reason in _REASONS:
        if re.match(pattern, path):
            return f"{reason} {_LOCAL}"
    return f"This function is switched off in the online demo. {_LOCAL}"


def clean_settings(raw: dict) -> dict:
    """Keep only known-safe settings; refuse choices the demo does not offer."""
    if not isinstance(raw, dict):
        raise ValueError("Settings must be a JSON object.")
    clean = {k: raw[k] for k in _PASS_THROUGH if raw.get(k) is not None}

    algorithm = raw.get("algorithm")
    if algorithm:
        if algorithm not in ALGORITHMS:
            raise ValueError(f"Algorithm '{algorithm}' is not in the online demo. {_LOCAL}")
        clean["algorithm"] = algorithm

    model = raw.get("model") or MODELS[0]
    if not algorithm and model not in MODELS:
        raise ValueError(f"Model '{model}' is not in the online demo. {_LOCAL}")
    clean["model"] = model if model in MODELS else MODELS[0]

    fmt = raw.get("format") or "auto"
    if fmt not in FORMATS:
        raise ValueError(f"Format '{fmt}' is not in the online demo. {_LOCAL}")
    clean["format"] = fmt

    if raw.get("blend_model"):
        raise ValueError(f"Blending two models is not in the online demo. {_LOCAL}")

    filters = dict(raw.get("filters") or {})
    if filters.get("face_restore"):
        raise ValueError(f"Face restore is not in the online demo. {_LOCAL}")
    if filters:
        clean["filters"] = filters

    clean.update(device="auto", tile=256, mid_pass_previews=False)
    return clean


def check_input(width: int, height: int) -> None:
    if width * height > MAX_PIXELS:
        raise ValueError(
            f"The online demo accepts up to {MAX_PIXELS / 1e6:.1f} megapixels; "
            f"this image is {width}x{height}. {_LOCAL}"
        )


def check_output(scale: float, width: int, height: int) -> None:
    if scale > MAX_SCALE or max(width, height) > MAX_OUTPUT_EDGE:
        raise ValueError(
            f"The online demo makes results up to {MAX_OUTPUT_EDGE} px and {MAX_SCALE}x; "
            f"this request is {width}x{height}. Choose a smaller scale. {_LOCAL}"
        )

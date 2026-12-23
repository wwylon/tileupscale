"""Limits of the public demo. No heavy imports, so tests can load it directly."""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

MAX_PIXELS = 2048 * 2048  # input; larger images are refused, never shrunk
MAX_OUTPUT_EDGE = 8192
MAX_SCALE = 8
GPU_SECONDS = 60
PENDING_TTL_S = 600  # uploaded but never started (closed tab)
CANCEL_FLAG = "cancel.flag"  # file in the job folder; reaches the GPU process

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
    "zh": "在线演示：图片会上传到 Hugging Face 进行处理。安装 tileupscale 即可让图片留在自己的电脑上。",
    "ar": "نسخة تجريبية: تُرفع صورتك إلى Hugging Face لمعالجتها. "
    "ثبّت tileupscale لتبقى صورك على حاسوبك.",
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
    "bit_depth",
    "draft",
    "keep_metadata",
)

# Visitor messages, in the app's UI languages.
LANGUAGES = ("en", "pl", "zh", "ar")
_TEXT = {
    'install': (
        'Install tileupscale on your own computer to use it: pip install tileupscale',
        'Aby z tego korzystać, zainstaluj tileupscale na swoim komputerze: pip install tileupscale',
        '如需使用，请在自己的电脑上安装 tileupscale：pip install tileupscale',
        'لاستخدامها، ثبّت tileupscale على حاسوبك: pip install tileupscale',
    ),
    'off': (
        'This function is switched off in the online demo.',
        'Ta funkcja jest wyłączona w wersji online.',
        '在线演示中已关闭此功能。',
        'هذه الوظيفة متوقفة في النسخة التجريبية على الإنترنت.',
    ),
    'models': (
        'Adding or downloading models is switched off in the online demo.',
        'Dodawanie i pobieranie modeli jest wyłączone w wersji online.',
        '在线演示中无法添加或下载模型。',
        'إضافة النماذج وتنزيلها متوقفان في النسخة التجريبية.',
    ),
    'compare': (
        'Model comparison needs more GPU time than the online demo has.',
        'Porównywanie modeli wymaga więcej czasu GPU, niż ma wersja online.',
        '模型对比所需的 GPU 时间超出在线演示的限额。',
        'مقارنة النماذج تحتاج إلى وقت GPU أكثر مما تتيحه النسخة التجريبية.',
    ),
    'zip': (
        'ZIP download of many results is switched off in the online demo.',
        'Pobieranie wielu wyników jako ZIP jest wyłączone w wersji online.',
        '在线演示中无法将多个结果打包为 ZIP 下载。',
        'تنزيل عدة نتائج في ملف ZIP متوقف في النسخة التجريبية.',
    ),
    'benchmark': (
        'The benchmark measures your own hardware.',
        'Test wydajności mierzy Twój własny sprzęt.',
        '基准测试用于测量您自己的硬件。',
        'اختبار الأداء يقيس عتادك الخاص.',
    ),
    'pause': (
        'Pause and resume are switched off in the online demo.',
        'Wstrzymywanie i wznawianie jest wyłączone w wersji online.',
        '在线演示中无法暂停和继续。',
        'الإيقاف المؤقت والاستئناف متوقفان في النسخة التجريبية.',
    ),
    'tiles': (
        'Map tiles are not in the online demo.',
        'Kafelki map nie są dostępne w wersji online.',
        '在线演示不支持导出地图切片。',
        'تصدير بلاطات الخرائط غير متاح في النسخة التجريبية.',
    ),
    'settings': (
        'Settings must be a JSON object.',
        'Ustawienia muszą być obiektem JSON.',
        '设置必须是 JSON 对象。',
        'يجب أن تكون الإعدادات كائن JSON.',
    ),
    'algorithm': (
        "Algorithm '{name}' is not in the online demo.",
        'Algorytm „{name}” nie jest dostępny w wersji online.',
        '在线演示不提供算法“{name}”。',
        'الخوارزمية «{name}» غير متاحة في النسخة التجريبية.',
    ),
    'model': (
        "Model '{name}' is not in the online demo.",
        'Model „{name}” nie jest dostępny w wersji online.',
        '在线演示不提供模型“{name}”。',
        'النموذج «{name}» غير متاح في النسخة التجريبية.',
    ),
    'format': (
        "Format '{name}' is not in the online demo.",
        'Format „{name}” nie jest dostępny w wersji online.',
        '在线演示不提供格式“{name}”。',
        'الصيغة «{name}» غير متاحة في النسخة التجريبية.',
    ),
    'blend': (
        'Blending two models is not in the online demo.',
        'Mieszanie dwóch modeli nie jest dostępne w wersji online.',
        '在线演示不支持混合两个模型。',
        'مزج نموذجين غير متاح في النسخة التجريبية.',
    ),
    'input': (
        'The online demo accepts up to {limit} megapixels; this image is {width}x{height}.',
        'Wersja online przyjmuje obrazy do {limit} megapikseli; ten ma {width}x{height}.',
        '在线演示最多接受 {limit} 百万像素；此图片为 {width}x{height}。',
        'تقبل النسخة التجريبية حتى {limit} ميغابكسل؛ هذه الصورة {width}x{height}.',
    ),
    'output': (
        'The online demo makes results up to {edge} px and {scale}x; this request is {width}x{height}. Choose a smaller scale.',
        'Wersja online tworzy wyniki do {edge} px i {scale}x; to zlecenie to {width}x{height}. Wybierz mniejszą skalę.',
        '在线演示的结果最大为 {edge} 像素、{scale} 倍；本次请求为 {width}x{height}。请选择较小的倍数。',
        'تُنتج النسخة التجريبية نتائج حتى {edge} بكسل و{scale}x؛ هذا الطلب {width}x{height}. اختر تكبيرًا أصغر.',
    ),
}
# Messages that end with the "install it yourself" line.
_NO_INSTALL = ("settings",)


def message(key: str, lang: str = "en", **values) -> str:
    column = LANGUAGES.index(lang) if lang in LANGUAGES else 0
    text = _TEXT[key][column].format(**values)
    return text if key in _NO_INSTALL else f"{text} {_TEXT['install'][column]}"


class Refused(ValueError):
    """A request outside the demo's limits; ``str()`` is English."""

    def __init__(self, key: str, **values) -> None:
        super().__init__(message(key, **values))
        self.key, self.values = key, values

    def text(self, lang: str) -> str:
        return message(self.key, lang, **self.values)

_ALLOWED = (
    ("GET", r"/api/(system|models|algorithms|presets|about|license|updates|help)"),
    ("GET", r"/api/(help|locales)/[\w.-]+"),
    ("POST", r"/api/(estimate|suggest|decode-preview|preflight|presets/apply|jobs)"),
    ("GET", r"/api/jobs/interrupted"),
    ("GET", r"/api/jobs/[0-9a-f]{32}(/(events|result|preview|display|quality|passes/\d+))?"),
    ("POST", r"/api/jobs/[0-9a-f]{32}/cancel"),
)

_REASONS = (
    (r"/api/models", "models"),
    (r"/api/compare", "compare"),
    (r"/api/zip", "zip"),
    (r"/api/benchmark", "benchmark"),
    (r"/api/jobs/.*(pause|resume)", "pause"),
)


def allowed(method: str, path: str) -> bool:
    if method in ("HEAD", "OPTIONS"):
        method = "GET"
    return any(m == method and re.fullmatch(p, path) for m, p in _ALLOWED)


def blocked_reason(path: str, lang: str = "en") -> str:
    key = next((k for pattern, k in _REASONS if re.match(pattern, path)), "off")
    return message(key, lang)


def clean_settings(raw: dict) -> dict:
    """Keep only known-safe settings; refuse choices the demo does not offer."""
    if not isinstance(raw, dict):
        raise Refused("settings")
    clean = {k: raw[k] for k in _PASS_THROUGH if raw.get(k) is not None}
    if raw.get("export_tiles"):
        raise Refused("tiles")

    algorithm = raw.get("algorithm")
    if algorithm:
        if algorithm not in ALGORITHMS:
            raise Refused("algorithm", name=algorithm)
        clean["algorithm"] = algorithm

    model = raw.get("model") or MODELS[0]
    if not algorithm and model not in MODELS:
        raise Refused("model", name=model)
    clean["model"] = model if model in MODELS else MODELS[0]

    fmt = raw.get("format") or "auto"
    if fmt not in FORMATS:
        raise Refused("format", name=fmt)
    clean["format"] = fmt

    if raw.get("blend_model"):
        raise Refused("blend")

    filters = dict(raw.get("filters") or {})
    if filters:
        clean["filters"] = filters

    clean.update(device="auto", tile=256, mid_pass_previews=False)
    return clean


def check_input(width: int, height: int) -> None:
    if width * height > MAX_PIXELS:
        limit = f"{MAX_PIXELS / 1e6:.1f}"
        raise Refused("input", limit=limit, width=width, height=height)


def check_output(scale: float, width: int, height: int) -> None:
    if scale > MAX_SCALE or max(width, height) > MAX_OUTPUT_EDGE:
        raise Refused(
            "output", edge=MAX_OUTPUT_EDGE, scale=MAX_SCALE, width=width, height=height
        )


def stale_pending(
    pending: Iterable[tuple[str, float]], now: float, capacity: int
) -> list[str]:
    """Ids of never-started jobs to drop so no visitor can fill the queue.

    ``pending`` is ``(job_id, created_at)``. Expired ones always go; then the
    oldest go until one slot is free for the next upload.
    """
    ordered = sorted(pending, key=lambda item: item[1])
    expired = [jid for jid, created in ordered if now - created > PENDING_TTL_S]
    live = [jid for jid, created in ordered if now - created <= PENDING_TTL_S]
    excess = max(0, len(live) - max(0, capacity - 1))
    return expired + live[:excess]


def cancel_requested(job_dir: Path | str) -> bool:
    return (Path(job_dir) / CANCEL_FLAG).exists()

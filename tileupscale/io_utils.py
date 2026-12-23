"""Image I/O: input normalization, alpha handling, output format selection."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

# Largest image we open. Pillow raises above twice MAX_IMAGE_PIXELS, and its default
# (179 MP) would refuse our own 200 MP results. Never lower a limit the host app raised.
MAX_INPUT_PIXELS = 220_000_000
if Image.MAX_IMAGE_PIXELS is not None and MAX_INPUT_PIXELS // 2 > Image.MAX_IMAGE_PIXELS:
    Image.MAX_IMAGE_PIXELS = MAX_INPUT_PIXELS // 2

# Longest side each format can store; checked before the upscale starts.
FORMAT_MAX_EDGE = {
    "webp": 16_383,
    "jpeg": 65_500,
    "jpeg_exif": 65_500,
    "psd": 30_000,
    "psb": 300_000,
}

# Auto format switches from PNG to TIFF when the long edge exceeds this (px).
LONG_EDGE_TIFF_THRESHOLD = 20_000

# Formats the product accepts for JobSettings / CLI
OUTPUT_FORMATS = (
    "auto",
    "png",
    "jpeg",
    "jpeg_exif",
    "webp",
    "tiff",
    "bmp",
    "tga",
    "jp2",
    "psd",
    "psb",
)

# Input extensions accepted by CLI / web (browsers cannot preview all of these).
# Raster only — vector formats (SVG, EPS, …) are rejected.
INPUT_SUFFIXES = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".tif",
        ".tiff",
        ".bmp",
        ".tga",
        ".psd",
        ".psb",
        ".jp2",
        ".j2k",
        ".jpf",
        ".jpx",
    }
)

# Explicitly blocked even if a browser reports image/* for them.
VECTOR_SUFFIXES = frozenset(
    {
        ".svg",
        ".svgz",
        ".eps",
        ".ai",
        ".emf",
        ".wmf",
    }
)
VECTOR_MIME_PREFIXES = (
    "image/svg",
    "image/svg+xml",
    "application/postscript",
    "application/illustrator",
)

TIFF_COMPRESSIONS = ("lzw", "jpeg", "none", "deflate", "zstd")


def is_vector_input(filename: str | None = None, content_type: str | None = None) -> bool:
    """True for SVG / EPS / AI / EMF / WMF (not supported by the raster pipeline)."""
    suffix = Path(filename or "").suffix.lower()
    if suffix in VECTOR_SUFFIXES:
        return True
    ctype = (content_type or "").split(";")[0].strip().lower()
    if not ctype:
        return False
    return any(ctype == p or ctype.startswith(p + "+") for p in VECTOR_MIME_PREFIXES) or ctype in VECTOR_MIME_PREFIXES


def require_raster_suffix(filename: str | None) -> str:
    """Return lowercased suffix if allowed; raise ValueError for vector / unknown."""
    suffix = (Path(filename or "input.bin").suffix or ".bin").lower()
    if suffix in VECTOR_SUFFIXES or is_vector_input(filename):
        raise ValueError(
            f"Vector images are not supported ({suffix or 'unknown'}). "
            "Rasterize to PNG, TIFF, or another supported bitmap format first."
        )
    if suffix not in INPUT_SUFFIXES:
        raise ValueError(
            f"Unsupported input type {suffix}. "
            f"Allowed: {', '.join(sorted(INPUT_SUFFIXES))}"
        )
    return suffix


def probe_image_size(path: Path | str) -> tuple[int, int]:
    """Return (width, height) as displayed (EXIF rotation applied), without decoding pixels."""
    with Image.open(path) as im:
        w, h = int(im.size[0]), int(im.size[1])
        try:
            orientation = im.getexif().get(0x0112)
        except Exception:  # noqa: BLE001 — broken EXIF: the loader ignores it too
            orientation = None
    return (h, w) if orientation in (5, 6, 7, 8) else (w, h)


@dataclass
class ImageMeta:
    """Optional sidecar metadata preserved across the pipeline."""

    exif: bytes | None = None
    icc_profile: bytes | None = None
    info: dict[str, Any] = field(default_factory=dict)
    # Native channel depth of the source (8 or 16). Used by ``bit_depth=auto``.
    source_bit_depth: int = 8


def load_rgba(path: Path) -> tuple[np.ndarray, np.ndarray | None, str]:
    """
    Load image once as uint8 RGB (plus optional alpha).
    Returns (rgb, alpha_or_none, original_mode).
    """
    rgb, alpha, mode, _meta = load_rgba_with_meta(path)
    return rgb, alpha, mode


def _strip_orientation_exif(exif_bytes: bytes | None) -> bytes | None:
    """Drop Orientation (tag 0x0112) after we have transposed the pixels."""
    if not exif_bytes:
        return None
    try:
        from PIL import Image

        im = Image.new("RGB", (1, 1))
        im.info["exif"] = exif_bytes
        exif = im.getexif()
        if 0x0112 in exif:
            del exif[0x0112]
        data = exif.tobytes()
        return data or None
    except Exception:  # noqa: BLE001
        return exif_bytes


def _fill_transparent_rgb(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Replace RGB under fully transparent pixels with nearest opaque colour."""
    if alpha is None or rgb is None:
        return rgb
    mask = alpha == 0
    if not np.any(mask) or np.all(mask):
        return rgb
    opaque = ~mask
    # Cheap fill: use mean of opaque pixels (avoids dark SR fringes on A=0).
    fill = rgb[opaque].mean(axis=0).astype(rgb.dtype)
    out = rgb.copy()
    out[mask] = fill
    return out


def _pil_to_rgba(
    img: Image.Image, *, meta: ImageMeta | None = None
) -> tuple[np.ndarray, np.ndarray | None, str, ImageMeta]:
    from PIL import ImageOps

    original_mode = img.mode
    meta = meta or ImageMeta()
    try:
        raw_exif = img.info.get("exif")
        if raw_exif:
            meta.exif = bytes(raw_exif)
        elif hasattr(img, "getexif"):
            exif_obj = img.getexif()
            if exif_obj:
                meta.exif = exif_obj.tobytes()
    except Exception:  # noqa: BLE001
        pass
    # Apply EXIF orientation to pixels, then drop the tag so saves stay upright.
    try:
        img = ImageOps.exif_transpose(img)
        meta.exif = _strip_orientation_exif(meta.exif)
    except Exception:  # noqa: BLE001
        pass
    icc = img.info.get("icc_profile")
    if icc:
        meta.icc_profile = _rgb_icc(bytes(icc))
    meta.info = {k: v for k, v in img.info.items() if k not in ("exif", "icc_profile")}

    if img.mode == "P":
        img = img.convert("RGBA" if "transparency" in img.info else "RGB")
        original_mode = img.mode

    alpha: np.ndarray | None = None
    if img.mode in ("RGBA", "LA"):
        alpha = np.array(img.split()[-1], dtype=np.uint8)
        rgb = np.array(img.convert("RGB"), dtype=np.uint8)
        rgb = _fill_transparent_rgb(rgb, alpha)
        return rgb, alpha, "RGBA" if img.mode == "RGBA" else original_mode, meta

    if img.mode != "RGB":
        img = img.convert("RGB")

    return np.array(img, dtype=np.uint8), None, original_mode, meta


def to_uint8(arr: np.ndarray) -> np.ndarray:
    """8-bit view of float01 / integer pixels; uint8 is returned unchanged."""
    if arr.dtype == np.uint8:
        return arr
    if np.issubdtype(arr.dtype, np.floating):
        return (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    top = float(np.iinfo(arr.dtype).max)
    return (arr.astype(np.float32) / top * 255.0).clip(0, 255).round().astype(np.uint8)


def _rgb_icc(icc: bytes) -> bytes | None:
    """Drop CMYK / gray profiles: pixels are converted to RGB, so they would lie."""
    return None if icc[16:20] in (b"CMYK", b"GRAY") else icc


def _tiff_meta(page: Any, source_bits: int) -> ImageMeta:
    """ICC profile and DPI from a TIFF page."""
    meta = ImageMeta(source_bit_depth=source_bits)
    icc = page.tags.get(34675)  # InterColorProfile
    if icc is not None:
        meta.icc_profile = _rgb_icc(bytes(icc.value))
    x, y = page.tags.get(282), page.tags.get(283)  # X/YResolution
    unit = page.tags.get(296)
    per_inch = {2: 1.0, 3: 2.54}.get(int(unit.value) if unit is not None else 2)
    if x is not None and y is not None and per_inch is not None:
        (xn, xd), (yn, yd) = x.value, y.value
        if xd and yd:
            meta.info["dpi"] = (xn / xd * per_inch, yn / yd * per_inch)
    return meta


def _is_16bit_tiff(path: Path) -> bool:
    """True for upright 16-bit RGB(A) / gray TIFFs the tifffile reader handles.

    Pillow opens 16-bit RGB TIFFs as 8-bit mode "RGB", hiding the source depth.
    """
    try:
        import tifffile

        with tifffile.TiffFile(str(path)) as tif:
            page = tif.pages[0]
            orientation = page.tags.get(274)
            return (
                page.dtype == np.uint16
                and int(page.photometric) in (1, 2)  # MINISBLACK, RGB (not CMYK)
                and (orientation is None or int(orientation.value) == 1)
            )
    except Exception:  # noqa: BLE001 — not readable by tifffile: keep Pillow's view
        return False


def _is_16bit_png(path: Path) -> bool:
    """True when the PNG header says 16 bits per channel."""
    with open(path, "rb") as f:
        head = f.read(26)
    return head[:8] == b"\x89PNG\r\n\x1a\n" and head[24:25] == b"\x10"


def source_bits(path: Path) -> int:
    """Channel depth of the file (8 or 16), read from its header."""
    suffix = path.suffix.lower()
    if suffix == ".png":
        return 16 if _is_16bit_png(path) else 8
    if suffix in (".tif", ".tiff"):
        return 16 if _is_16bit_tiff(path) else 8
    return 8


def _read_16bit_png(path: Path, orientation: int) -> tuple[np.ndarray, np.ndarray | None]:
    """uint16 (rgb, alpha), upright. Pillow reduces these files to 8 bits."""
    import imagecodecs

    arr = imagecodecs.png_decode(path.read_bytes())
    if arr.dtype != np.uint16:
        raise ValueError(f"expected 16-bit PNG data, got {arr.dtype}")
    if arr.ndim == 2:
        arr = arr[..., None]
    if orientation in (5, 6, 7, 8):
        arr = arr.transpose(1, 0, 2)
    # After the transpose above, each orientation is a plain flip per axis.
    if orientation in (3, 4, 7, 8):
        arr = arr[::-1]
    if orientation in (2, 3, 6, 7):
        arr = arr[:, ::-1]
    alpha = arr[..., -1].copy() if arr.shape[2] in (2, 4) else None
    rgb = arr[..., :3].copy() if arr.shape[2] >= 3 else np.repeat(arr[..., :1], 3, axis=2)
    return (rgb if alpha is None else _fill_transparent_rgb(rgb, alpha)), alpha


def _to_uint8_display(arr: np.ndarray) -> tuple[np.ndarray, int]:
    """Convert any array to uint8 for the SR pipeline; return (u8, source_bit_depth)."""
    if arr.dtype == np.uint8:
        return arr, 8
    if np.issubdtype(arr.dtype, np.floating):
        mx = float(np.nanmax(arr)) if arr.size else 0.0
        if mx <= 1.0 + 1e-6:
            return (arr * 255.0).clip(0, 255).astype(np.uint8), 16
        return np.clip(arr, 0, 255).astype(np.uint8), 8
    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        src_bits = 16 if info.max > 255 else 8
        if info.max > 0:
            return (
                (arr.astype(np.float32) / float(info.max) * 255.0)
                .clip(0, 255)
                .astype(np.uint8),
                src_bits,
            )
        return np.clip(arr, 0, 255).astype(np.uint8), src_bits
    return np.clip(arr, 0, 255).astype(np.uint8), 8


def _to_float01(arr: np.ndarray) -> tuple[np.ndarray, int]:
    """Convert any array to float32 [0, 1]; return (f01, source_bit_depth)."""
    if np.issubdtype(arr.dtype, np.floating):
        mx = float(np.nanmax(arr)) if arr.size else 0.0
        if mx <= 1.0 + 1e-6:
            return np.clip(arr.astype(np.float32), 0.0, 1.0), 16
        return (np.clip(arr.astype(np.float32), 0.0, 255.0) / 255.0), 8
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0, 8
    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        src_bits = 16 if info.max > 255 else 8
        mx = float(info.max) if info.max > 0 else 1.0
        return (arr.astype(np.float32) / mx).clip(0.0, 1.0), src_bits
    return np.clip(arr.astype(np.float32), 0.0, 1.0), 8


def rgb_to_float01(rgb: np.ndarray) -> np.ndarray:
    """uint8/uint16/float HWC → float32 [0, 1]."""
    f01, _ = _to_float01(rgb)
    return f01


def _load_via_tifffile(
    path: Path,
    *,
    prefer_float01: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, str, ImageMeta]:
    import tifffile

    with tifffile.TiffFile(str(path)) as tif:
        page = tif.pages[0]
        arr = page.asarray()
        planar = getattr(page, "planarconfig", None)
        # tifffile: 1=chunky/contiguous, 2=planar. Fall back carefully.
        is_planar = planar == 2
        file_meta = _tiff_meta(page, 8)
    convert = _to_float01 if prefer_float01 else _to_uint8_display
    if arr.ndim == 2:
        rgb = np.stack([arr, arr, arr], axis=-1)
        rgb_out, src_bits = convert(rgb)
        file_meta.source_bit_depth = src_bits
        file_meta.icc_profile = None  # gray profile does not describe RGB output
        return rgb_out, None, "L", file_meta
    if arr.ndim == 3 and is_planar and arr.shape[0] in (3, 4):
        arr = np.moveaxis(arr, 0, -1)
    elif (
        arr.ndim == 3
        and arr.shape[0] in (3, 4)
        and arr.shape[0] < arr.shape[1]
        and arr.shape[0] < arr.shape[2]
        and planar is None
    ):
        # Heuristic only when IFD lacks planarconfig and first axis is tiny.
        arr = np.moveaxis(arr, 0, -1)
    if arr.ndim != 3:
        raise ValueError(f"Unsupported TIFF shape {arr.shape}")
    arr, src_bits = convert(arr)
    meta = file_meta
    meta.source_bit_depth = src_bits
    if arr.shape[2] >= 4:
        return arr[:, :, :3].copy(), arr[:, :, 3].copy(), "RGBA", meta
    if arr.shape[2] == 3:
        return arr.copy(), None, "RGB", meta
    if arr.shape[2] == 1:
        rgb = np.repeat(arr, 3, axis=2)
        return rgb, None, "L", meta
    raise ValueError(f"Unsupported TIFF channels {arr.shape[2]}")


def _load_via_psd(
    path: Path,
) -> tuple[np.ndarray, np.ndarray | None, str, ImageMeta]:
    try:
        from psd_tools import PSDImage
    except ImportError as exc:
        raise RuntimeError(
            "PSD/PSB input requires the psd-tools package. "
            'Install with: pip install "psd-tools"'
        ) from exc
    psd = PSDImage.open(path)
    composite = psd.composite()
    if composite is None:
        raise ValueError("PSD has no composite image")
    return _pil_to_rgba(composite)


def load_rgba_with_meta(
    path: Path,
    *,
    prefer_float01: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, str, ImageMeta]:
    """Like ``load_rgba`` but also returns EXIF / ICC when present.

    Tries Pillow first, then format-specific readers (TIFF via tifffile,
    PSD/PSB via psd-tools) so web/CLI can accept formats browsers cannot decode.

    When ``prefer_float01`` is True (16-bit preserve path), returns float32 RGB
    in ``[0, 1]`` instead of uint8 so strip accumulation keeps source precision.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    errors: list[str] = []

    if prefer_float01 and suffix in (".tif", ".tiff"):
        try:
            return _load_via_tifffile(path, prefer_float01=True)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"tifffile: {exc}")

    if suffix in (".psd", ".psb"):
        try:
            rgb, alpha, mode, meta = _load_via_psd(path)
            if prefer_float01:
                rgb = rgb_to_float01(rgb)
                if alpha is not None:
                    alpha, _ = _to_float01(alpha)
            return rgb, alpha, mode, meta
        except Exception as exc:  # noqa: BLE001
            errors.append(f"psd-tools: {exc}")
            # Fall through — Pillow can open some flat PSDs

    try:
        with Image.open(path) as img:
            img.load()
            rgb, alpha, mode, meta = _pil_to_rgba(img.copy())
            if source_bits(path) == 16:
                meta.source_bit_depth = 16
                if suffix == ".png" and "transparency" not in img.info:
                    try:
                        turn = int(img.getexif().get(0x0112, 1) or 1)
                        rgb, alpha = _read_16bit_png(path, turn)
                    except Exception:  # noqa: BLE001 — keep Pillow's 8-bit pixels
                        pass
                    if not prefer_float01:
                        rgb = to_uint8(rgb)
                        alpha = None if alpha is None else to_uint8(alpha)
            if prefer_float01:
                rgb = rgb_to_float01(rgb)
                if alpha is not None:
                    alpha, _ = _to_float01(alpha)
                if meta.source_bit_depth < 16 and getattr(img, "mode", "") in (
                    "I;16",
                    "I;16B",
                    "I;16L",
                    "I",
                ):
                    meta.source_bit_depth = 16
            return rgb, alpha, mode, meta
    except Exception as exc:  # noqa: BLE001
        errors.append(f"Pillow: {exc}")

    if suffix in (".tif", ".tiff") and not prefer_float01:
        try:
            return _load_via_tifffile(path, prefer_float01=False)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"tifffile: {exc}")

    if suffix in (".psd", ".psb"):
        try:
            rgb, alpha, mode, meta = _load_via_psd(path)
            if prefer_float01:
                rgb = rgb_to_float01(rgb)
                if alpha is not None:
                    alpha, _ = _to_float01(alpha)
            return rgb, alpha, mode, meta
        except Exception as exc:  # noqa: BLE001
            errors.append(f"psd-tools: {exc}")

    detail = "; ".join(errors) if errors else "unknown error"
    raise ValueError(f"Cannot load image {path.name}: {detail}")


def _normalize_fmt(fmt: str, long_edge: int) -> str:
    use = (fmt or "auto").lower().replace("-", "_")
    if use in ("jpg",):
        use = "jpeg"
    if use in ("tif",):
        use = "tiff"
    if use in ("jpeg2000", "j2k", "jpeg_2000"):
        use = "jp2"
    if use == "exif_jpeg":
        use = "jpeg_exif"
    if use == "auto":
        use = "tiff" if long_edge > LONG_EDGE_TIFF_THRESHOLD else "png"
    return use


def _ext_for_fmt(use: str) -> str:
    return {
        "png": ".png",
        "jpeg": ".jpg",
        "jpeg_exif": ".jpg",
        "webp": ".webp",
        "tiff": ".tif",
        "bmp": ".bmp",
        "tga": ".tga",
        "jp2": ".jp2",
        "psd": ".psd",
        "psb": ".psb",
    }.get(use, ".png")


def check_output_format(fmt: str, width: int, height: int) -> None:
    """Raise ValueError when ``fmt`` cannot store an image this large."""
    edge = max(width, height)
    use = _normalize_fmt(fmt, edge)
    limit = FORMAT_MAX_EDGE.get(use)
    if limit is not None and edge > limit:
        raise ValueError(
            f"{use.replace('_', '-').upper()} cannot store {width}×{height}: its longest side "
            f"is limited to {limit} px. Use TIFF or PNG, or a smaller size."
        )


def output_extension(fmt: str, width: int, height: int, bit_depth: int = 8) -> str:
    """Extension (with dot) ``save_image`` will write for this format and size."""
    if bit_depth == 16:
        return ".tif"
    return _ext_for_fmt(_normalize_fmt(fmt, max(width, height)))


def resolve_output_bit_depth(
    bit_depth: int | str | None,
    meta: ImageMeta | None,
) -> int:
    """Return 8 or 16 for the save path."""
    if bit_depth is None or bit_depth == 8 or str(bit_depth) == "8":
        return 8
    if bit_depth == 16 or str(bit_depth) == "16":
        return 16
    # auto
    src = int(getattr(meta, "source_bit_depth", 8) or 8) if meta else 8
    return 16 if src >= 16 else 8


def save_image(
    rgb: np.ndarray,
    path: Path,
    original_mode: str,
    alpha: np.ndarray | None,
    tiff_compression: str = "lzw",
    fmt: str = "auto",
    quality: int = 90,
    meta: ImageMeta | None = None,
    bit_depth: int | str = 8,
    keep_exif: bool = False,
) -> Path:
    """
    Save upscaled image. Auto uses TIFF when the long edge exceeds LONG_EDGE_TIFF_THRESHOLD.

    Formats: auto|png|jpeg|jpeg_exif|webp|tiff|bmp|tga|jp2|psd|psb
    TIFF compression: lzw|jpeg|none|deflate|zstd
    ``bit_depth`` 16 writes uint16 TIFF/PNG (other formats stay 8-bit).
    """
    path = Path(path)
    rgb_arr = np.ascontiguousarray(rgb)
    if rgb_arr.ndim == 2:
        rgb_arr = np.stack([rgb_arr, rgb_arr, rgb_arr], axis=-1)
    elif rgb_arr.shape[2] == 1:
        rgb_arr = np.concatenate([rgb_arr, rgb_arr, rgb_arr], axis=2)
    rgb_arr = np.ascontiguousarray(rgb_arr[:, :, :3])
    is_float = np.issubdtype(rgb_arr.dtype, np.floating)
    rgb_u8 = np.ascontiguousarray(to_uint8(rgb_arr))
    pil = Image.fromarray(rgb_u8, mode="RGB")

    alpha_for_rgba = None
    if alpha is not None and original_mode in ("RGBA", "LA"):
        h, w = rgb_u8.shape[:2]
        a = np.asarray(alpha)
        if a.ndim == 3:
            a = a[:, :, 0]
        a_u8 = np.ascontiguousarray(to_uint8(a))
        alpha_for_rgba = a
        alpha_pil = Image.fromarray(a_u8, mode="L")
        if alpha_pil.size != (w, h):
            alpha_pil = alpha_pil.resize((w, h), Image.Resampling.LANCZOS)
        pil = pil.convert("RGBA")
        pil.putalpha(alpha_pil)

    long_edge = max(rgb.shape[:2])
    use = _normalize_fmt(fmt, long_edge)
    path = path.with_suffix(_ext_for_fmt(use))
    meta = meta or ImageMeta()
    icc = meta.icc_profile
    exif = meta.exif if keep_exif else None
    out_bits = resolve_output_bit_depth(bit_depth, meta)

    if out_bits == 16:
        # 16-bit output is TIFF-only (print / archival); other formats stay 8-bit.
        path = path.with_suffix(".tif")

    def write_to(path: Path, suffix: str) -> None:
        if out_bits == 16:
            _save_uint16(
                rgb_arr if (is_float or rgb_arr.dtype == np.uint16) else rgb_u8,
                path,
                alpha=np.asarray(alpha_for_rgba) if pil.mode == "RGBA" and alpha is not None else None,
                tiff_compression=tiff_compression,
                meta=meta,
            )
            return

        if use == "tiff" or suffix in (".tif", ".tiff"):
            _save_tiff(pil, path, tiff_compression, meta=meta)
        elif use in ("jpeg", "jpeg_exif") or suffix in (".jpg", ".jpeg"):
            _save_jpeg(pil, path, quality=quality, preserve_exif=keep_exif or use == "jpeg_exif", meta=meta)
        elif use == "webp" or suffix == ".webp":
            kwargs: dict[str, Any] = {"format": "WEBP", "quality": int(quality)}
            if icc:
                kwargs["icc_profile"] = icc
            if pil.mode == "RGBA":
                kwargs["lossless"] = False
            if exif:
                kwargs["exif"] = exif
            pil.save(path, **kwargs)
        elif use == "bmp" or suffix == ".bmp":
            _save_bmp(pil, path)
        elif use == "tga" or suffix == ".tga":
            _save_tga(pil, path)
        elif use == "jp2" or suffix in (".jp2", ".j2k"):
            _save_jp2(pil, path, quality=quality)
        elif use in ("psd", "psb") or suffix in (".psd", ".psb"):
            _save_psd(pil, path, psb=(use == "psb" or suffix == ".psb"))
        else:
            # Level 3 takes about half the time of the default 6 for a ~5% larger file.
            kwargs = {"format": "PNG", "compress_level": 3}
            if icc:
                kwargs["icc_profile"] = icc
            if dpi := _dpi(meta):
                kwargs["dpi"] = dpi
            if exif:
                kwargs["exif"] = exif
            pil.save(path, **kwargs)

    # Write next to the target, then rename: a crash never leaves a broken result file.
    final = path
    path = final.with_name(final.name + ".part")
    try:
        write_to(path, final.suffix.lower())
        os.replace(path, final)
    finally:
        path.unlink(missing_ok=True)
    return final


def _save_uint16(
    rgb: np.ndarray,
    path: Path,
    *,
    alpha: np.ndarray | None,
    tiff_compression: str,
    meta: ImageMeta | None = None,
) -> None:
    """Write BigTIFF uint16 from float01, uint16, or uint8 display buffer."""
    import tifffile

    rgb_arr = np.asarray(rgb)
    if np.issubdtype(rgb_arr.dtype, np.floating):
        rgb16 = (np.clip(rgb_arr, 0.0, 1.0) * 65535.0).round().astype(np.uint16)
    elif rgb_arr.dtype == np.uint16:
        rgb16 = rgb_arr
    else:
        rgb16 = (rgb_arr.astype(np.float32) / 255.0 * 65535.0).round().astype(np.uint16)
    if alpha is not None:
        a = np.asarray(alpha)
        if a.ndim == 3:
            a = a[:, :, 0]
        if np.issubdtype(a.dtype, np.floating):
            a16 = (np.clip(a, 0.0, 1.0) * 65535.0).round().astype(np.uint16)
        elif a.dtype == np.uint16:
            a16 = a
        else:
            a16 = (a.astype(np.float32) / 255.0 * 65535.0).round().astype(np.uint16)
        arr = np.dstack([rgb16, a16])
    else:
        arr = rgb16
    kwargs: dict[str, Any] = {"bigtiff": True}
    comp = (tiff_compression or "lzw").lower()
    if comp not in ("none",):
        if comp in ("deflate", "zip"):
            kwargs["compression"] = "adobe_deflate"
        elif comp == "zstd":
            kwargs["compression"] = "zstd"
        elif comp == "lzw":
            kwargs["compression"] = "lzw"
    kwargs.update(_tiff_tags(meta))
    tifffile.imwrite(str(path), arr, **kwargs)


def _dpi(meta: ImageMeta | None) -> tuple[float, float] | None:
    """Usable source DPI, or None."""
    dpi = meta.info.get("dpi") if meta is not None else None
    try:
        x, y = float(dpi[0]), float(dpi[1])  # type: ignore[index]
    except (TypeError, ValueError, IndexError, ZeroDivisionError):
        return None
    return (x, y) if x > 0 and y > 0 else None


def _flatten_on_white(pil: Image.Image) -> Image.Image:
    """RGB copy for formats without alpha; transparent areas become white."""
    if pil.mode != "RGBA":
        return pil.convert("RGB")
    bg = Image.new("RGB", pil.size, (255, 255, 255))
    bg.paste(pil, mask=pil.getchannel("A"))
    return bg


def _tiff_tags(meta: ImageMeta | None) -> dict[str, Any]:
    """``tifffile.imwrite`` arguments that carry colour profile and DPI."""
    tags: dict[str, Any] = {}
    if meta is None:
        return tags
    if meta.icc_profile:
        tags["iccprofile"] = meta.icc_profile
    dpi = _dpi(meta)
    if dpi:
        tags["resolution"] = dpi
        tags["resolutionunit"] = "INCH"
    return tags


def _save_bmp(pil: Image.Image, path: Path) -> None:
    """BMP via Pillow. Alpha is flattened onto black (BMP has no standard alpha)."""
    if pil.mode == "RGBA":
        bg = Image.new("RGB", pil.size, (0, 0, 0))
        bg.paste(pil, mask=pil.split()[-1])
        pil = bg
    elif pil.mode != "RGB":
        pil = pil.convert("RGB")
    pil.save(path, format="BMP")


def _save_tga(pil: Image.Image, path: Path) -> None:
    """TGA via Pillow; keeps RGBA when present."""
    if pil.mode not in ("RGB", "RGBA"):
        pil = pil.convert("RGBA" if "A" in pil.getbands() else "RGB")
    pil.save(path, format="TGA")


def _save_tiff(
    pil: Image.Image, path: Path, tiff_compression: str, *, meta: ImageMeta | None = None
) -> None:
    comp = (tiff_compression or "lzw").lower()
    if comp in ("deflate", "zip"):
        comp = "adobe_deflate"  # tifffile / PIL name variants
    try:
        import tifffile

        arr = np.array(pil)
        kwargs: dict[str, Any] = {"bigtiff": True}
        if comp == "none":
            pass
        elif comp in ("adobe_deflate", "deflate", "zip"):
            kwargs["compression"] = "adobe_deflate"
        elif comp == "zstd":
            kwargs["compression"] = "zstd"
        elif comp == "jpeg":
            kwargs["compression"] = "jpeg"
        elif comp == "lzw":
            kwargs["compression"] = "lzw"
        else:
            kwargs["compression"] = comp
        kwargs.update(_tiff_tags(meta))
        tifffile.imwrite(str(path), arr, **kwargs)
    except Exception:
        # Pillow fallback (limited compression choices)
        pil_comp = {
            "lzw": "tiff_lzw",
            "jpeg": "jpeg",
            "none": "raw",
            "adobe_deflate": "tiff_adobe_deflate",
            "deflate": "tiff_adobe_deflate",
            "zstd": "tiff_adobe_deflate",
        }.get(comp, "tiff_lzw")
        extra: dict[str, Any] = {}
        if meta is not None and meta.icc_profile:
            extra["icc_profile"] = meta.icc_profile
        pil.save(path, format="TIFF", compression=pil_comp, **extra)


def _save_jpeg(
    pil: Image.Image,
    path: Path,
    *,
    quality: int,
    preserve_exif: bool,
    meta: ImageMeta,
) -> None:
    pil = _flatten_on_white(pil)
    kwargs: dict[str, Any] = {
        "format": "JPEG",
        "quality": int(quality),
        "subsampling": 0,
    }
    if meta.icc_profile:
        kwargs["icc_profile"] = meta.icc_profile
    if dpi := _dpi(meta):
        kwargs["dpi"] = (round(dpi[0]), round(dpi[1]))
    if preserve_exif and meta.exif:
        kwargs["exif"] = meta.exif
    pil.save(path, **kwargs)


def _save_jp2(pil: Image.Image, path: Path, *, quality: int) -> None:
    if pil.mode == "RGBA":
        # JP2 can do RGBA via Pillow when codec supports it; flatten if needed
        try:
            pil.save(
                path,
                format="JPEG2000",
                quality_mode="rates",
                quality_layers=[max(1, int(100 - quality) // 5 + 1)],
            )
            return
        except Exception:
            pil = _flatten_on_white(pil)
    try:
        pil.save(
            path,
            format="JPEG2000",
            quality_mode="rates",
            quality_layers=[max(1, int(100 - quality) // 5 + 1)],
        )
        return
    except Exception:
        pass
    # imagecodecs fallback
    try:
        import imagecodecs

        arr = np.array(pil.convert("RGB"), dtype=np.uint8)
        data = imagecodecs.jpeg2k_encode(arr, level=max(1, min(100, quality)))
        path.write_bytes(data)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "JPEG 2000 save failed — need Pillow with OpenJPEG or imagecodecs"
        ) from exc


def _save_psd(pil: Image.Image, path: Path, *, psb: bool) -> None:
    """Flattened single-layer PSD/PSB via the minimal writer."""
    rgb = _flatten_on_white(pil)
    _save_psd_minimal(np.array(rgb, dtype=np.uint8), path, psb=psb)


def _save_psd_minimal(rgb: np.ndarray, path: Path, *, psb: bool) -> None:
    """Write a minimal flattened 8-bit RGB PSD/PSB (no layers).

    PSD (version 1) is limited to 30000 px. PSB (version 2) allows up to 300000 px.
    """
    import struct

    h, w = rgb.shape[:2]
    edge = max(h, w)
    if psb:
        if edge > 300_000:
            raise ValueError("Image exceeds Photoshop PSB dimension limit (300000 px)")
    elif edge > 30_000:
        raise ValueError("PSD exceeds 30000 px; use PSB for larger images")
    version = 2 if psb else 1
    # File header (26 bytes): 8BPS, version, reserved(6), channels, height, width, depth, mode
    header = b"8BPS" + struct.pack(">H", version)
    header += b"\x00" * 6
    header += struct.pack(">H", 3)  # channels
    header += struct.pack(">II", h, w)
    header += struct.pack(">HH", 8, 3)  # 8-bit, RGB

    # Empty color mode / resources / layer sections (length-prefixed)
    def u32(n: int) -> bytes:
        return struct.pack(">I", n)

    def u64(n: int) -> bytes:
        return struct.pack(">Q", n)

    color_mode = u32(0)
    resources = u32(0)
    # Layer and mask information length (0 = flattened only)
    layers = u64(0) if psb else u32(0)

    # Image data: one compression field then planar R,G,B (raw)
    # Spec: compression is a single uint16 for the whole image data, then channel planes
    planes = b"".join(rgb[:, :, c].tobytes() for c in range(3))
    image_data = struct.pack(">H", 0) + planes  # 0 = raw

    path.write_bytes(header + color_mode + resources + layers + image_data)


def lanczos_resize(img: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Anti-aliased Lanczos resize, band by band (low memory, also from a memmap).

    Float input stays float (16-bit path); Lanczos ringing is clipped to [0, 1].
    """
    from .rows import lanczos_resize as resize

    return resize(img, target_w, target_h)


DEFAULT_DISPLAY_MAX_EDGE = 4096
DEFAULT_THUMB_MAX_EDGE = 512


def write_preview_array(
    rgb: np.ndarray, alpha: np.ndarray | None, dest: Path | str, *, max_edge: int
) -> Path:
    """Write a browser-safe PNG with long edge ≤ ``max_edge`` from pixels in memory."""
    dest = Path(dest)
    h, w = rgb.shape[:2]
    ratio = min(1.0, max(16, int(max_edge)) / max(h, w))
    size = max(1, round(w * ratio)), max(1, round(h * ratio))

    def fit(a: np.ndarray) -> np.ndarray:
        return to_uint8(a if a.shape[1::-1] == size else lanczos_resize(a, *size))

    small = fit(rgb)
    if alpha is not None:
        small = np.dstack([small, fit(alpha)])
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(small)).save(dest, format="PNG", compress_level=1)
    return dest


def write_display_preview(
    src: Path | str,
    dest: Path | str,
    *,
    max_edge: int = DEFAULT_DISPLAY_MAX_EDGE,
) -> Path:
    """Write a PNG preview of an image file (browser-safe, long edge ≤ ``max_edge``).

    Full-resolution output stays on ``src`` / job result path for download.
    Uses ``load_rgba`` so TIFF/TGA/PSD/JP2 inputs preview correctly.
    """
    rgb, alpha, _mode = load_rgba(Path(src))
    return write_preview_array(rgb, alpha, dest, max_edge=max_edge)

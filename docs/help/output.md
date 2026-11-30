# Output

Formats: Auto (PNG, or TIFF / BigTIFF above 20,000 px), PNG, JPEG, EXIF-JPEG (keeps metadata), WebP, TIFF, BMP, TGA, JPEG 2000, PSD/PSB (flattened composite only). Set JPEG/WebP/JP2 quality and TIFF compression (LZW, Deflate, Zstd, JPEG, or none).

**Bit depth:** CLI `--bit-depth 8|16|auto`. `16` (or `auto` on 16-bit TIFF inputs) writes a uint16 BigTIFF—useful for print and gradients. Other formats stay 8-bit.

**Deep Zoom:** `--export-tiles dzi` also writes a `{stem}.dzi` + `{stem}_files/` pyramid next to the main file (cartography / huge frames without opening a multi‑GB TIFF).

Downloads use a name such as `{stem}_{scale}x.{ext}`.

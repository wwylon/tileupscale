# Wynik

Formaty: Auto (PNG lub TIFF / BigTIFF powyżej 20 000 px), PNG, JPEG, EXIF-JPEG (z metadanymi), WebP, TIFF, BMP, TGA, JPEG 2000, PSD/PSB (tylko spłaszczony obraz). Ustaw jakość JPEG/WebP/JP2 oraz kompresję TIFF (LZW, Deflate, Zstd, JPEG lub brak).

**Głębia bitowa:** CLI `--bit-depth 8|16|auto`. `16` (lub `auto` przy 16-bitowych TIFF) zapisuje BigTIFF uint16 — przydatne do druku i gradientów. Inne formaty pozostają 8-bitowe.

**Deep Zoom:** `--export-tiles dzi` zapisuje też `{stem}.dzi` + `{stem}_files/` obok głównego pliku (kartografia / ogromne klatki bez otwierania wielogigabajtowego TIFF).

Pobrania używają nazwy w stylu `{stem}_{scale}x.{ext}`.

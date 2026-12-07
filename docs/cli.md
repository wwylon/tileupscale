# Upscale CLI

```
tileupscale INPUT OUTPUT [options]
tileupscale batch INPUT_DIR OUTPUT_DIR [options]
tileupscale watch INPUT_DIR OUTPUT_DIR [--interval 2] [--once] [options]
tileupscale compare INPUT OUTPUT_DIR --crop x,y,w,h --models m1,m2   # also writes OUTPUT_DIR/compare_sheet.png
tileupscale models list|add|verify
tileupscale serve [--host 127.0.0.1] [--port 8787]
tileupscale mcp
```

## Common options

| Flag | Default | Notes |
| --- | --- | --- |
| `--scale`, `-s` | — | Mutually exclusive with `--target-size` |
| `--target-size`, `-t` | — | Long edge px |
| `--print-size` | — | `60x90cm`, `8.5x11in`, `200x300mm`: fit the image inside that print size at `--dpi` (aspect kept; box rotates to match the image). Not with `--scale`/`--target-size` |
| `--dpi` | 300 | DPI used by `--print-size` |
| `--dry-run` | off | `upscale` only: print output size, passes, time range and resource checks; write nothing |
| `--json` | off | With `--dry-run`: machine-readable report |
| `--json-events` | off | `upscale` only: stdout is one JSON object per line: `started`, engine progress (`loading_model`, `progress`, `tile`, `pass_complete`, `writing`), then `completed` (output path, size, seconds) or `error` (exit code 1). Not with `--dry-run` |
| `--model`, `-m` | RealESRGAN_x4plus | Built-in name or path |
| `--crop` | — | `x,y,w,h` |
| `--strength` | 1.0 | Blend with Lanczos |
| `--denoise` | 0.5 | wdn model |
| `--blend-model`, `--blend` | — | Second model + weight |
| `--format` | auto | png, jpeg, webp, tiff |
| `--quality` | 90 | JPEG/WebP |
| `--name-pattern` | none (single) / pattern (batch) | Single `upscale` writes exactly to OUTPUT; batch defaults to `{stem}_{scale}x_{model}.{ext}` |
| `--on-exists` | number | number, overwrite, skip |
| `--pre-denoise`, `--jpeg-clean`, `--edge`, `--grain` | 0 | Filters 0–1 |
| `--face-restore` | 0 | GFPGAN strength 0–1 (`tileupscale[face]` / torch+spandrel) |
| `--seamless` | off | Texture wrap |
| `--bit-depth` | 8 | `8` \| `16` \| `auto` (16 → uint16 TIFF) |
| `--export-tiles` | — | `dzi` writes a Deep Zoom pyramid next to the output |
| `--tile` | auto | |
| `--device` | auto | auto, cuda, cpu, mps |
| `--half` | off | fp16 CUDA |

`watch` polls `INPUT_DIR` for new images (same globs as `batch`), skips outputs that already exist, and exits cleanly on Ctrl+C. `--once` processes the current set and exits (tests / cron).

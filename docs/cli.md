# Upscale CLI

```
tileupscale INPUT OUTPUT [options]
tileupscale batch INPUT_DIR OUTPUT_DIR [options]
tileupscale watch INPUT_DIR OUTPUT_DIR [--interval 2] [--once] [options]
tileupscale compare INPUT OUTPUT_DIR --crop x,y,w,h --models m1,m2   # also writes OUTPUT_DIR/compare_sheet.png
tileupscale models list|add|verify
tileupscale serve [--host 127.0.0.1] [--port 8787]
tileupscale mcp
tileupscale doctor [--json] [--cpu]       # device, memory, disk, models, advice
```

## Common options

| Flag | Default | Notes |
| --- | --- | --- |
| `--scale`, `-s` | — | Mutually exclusive with `--target-size` |
| `--target-size`, `-t` | — | Long edge px |
| `--print-size` | — | `60x90cm`, `8.5x11in`, `200x300mm`: fit the image inside that print size at `--dpi` (aspect kept; box rotates to match the image). Not with `--scale`/`--target-size` |
| `--dpi` | 300 | DPI used by `--print-size`, also written into the file |
| `--dry-run` | off | `upscale` only: print output size, passes, time range and resource checks; write nothing |
| `--json` | off | With `--dry-run`: machine-readable report |
| `--json-events` | off | `upscale` only: stdout is one JSON object per line: `started`, engine progress (`loading_model`, `progress`, `tile`, `pass_complete`, `writing`), then `completed` (output path, size, seconds) or `error` (exit code 1). Not with `--dry-run` |
| `--model`, `-m` | RealESRGAN_x4plus | Built-in name or path |
| `--crop` | — | `x,y,w,h` |
| `--strength` | 1.0 | Blend with Lanczos |
| `--denoise` | off | 0–1, for `realesr-general-x4v3`. Exactly `0.5` still means "off" in this release (with a warning); a later one will apply it |
| `--blend-model`, `--blend` | — | Second model + weight |
| `--format` | auto | png, jpeg, webp, tiff |
| `--quality` | 90 | JPEG/WebP |
| `--name-pattern` | none (single) / pattern (batch) | Single `upscale` writes exactly to OUTPUT; batch defaults to `{stem}_{scale}x_{model}.{ext}` |
| `--on-exists` | number | number, overwrite, skip |
| `--pre-denoise`, `--jpeg-clean`, `--edge`, `--grain` | 0 | Filters 0–1 |
| `--seamless` | off | Texture wrap |
| `--bit-depth` | 8 | `8` \| `16` \| `auto` (16 → uint16 TIFF) |
| `--export-tiles` | — | `dzi` writes a Deep Zoom pyramid next to the output |
| `--tile` | auto | |
| `--device` | auto | auto, cuda, `cuda:1` (second GPU), cpu, mps |
| `--draft` | off | One model pass, then a plain resize. Only changes scales above the model's own (usually 4x): much faster, a little softer |
| `--keep-metadata` | off | Copy EXIF (PNG, JPEG, WebP) and the file date from the source |
| `--resume` | off | Save progress in a hidden folder next to the output. Run the same command again after a crash or Ctrl+C to continue; the folder is removed when the image is done. Needs disk space for every pass |
| `--low-priority` | off | Run below normal priority, so the computer stays responsive |
| `--recursive`, `-r` | off | `batch` only: include subfolders and keep their layout |
| `--half` / `--no-half` | automatic | Half precision (fp16) on NVIDIA GPUs. Automatic: on for RTX cards with RealESRGAN models, off otherwise |

`watch` polls `INPUT_DIR` for new images (same formats as `batch`), skips outputs that already exist, and exits cleanly on Ctrl+C. `--once` processes the current set and exits (tests / cron).

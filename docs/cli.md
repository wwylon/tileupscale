# Upscale CLI

```
tileupscale INPUT OUTPUT [options]
tileupscale batch INPUT_DIR OUTPUT_DIR [options]
tileupscale watch INPUT_DIR OUTPUT_DIR [--interval 2] [--once] [options]
tileupscale compare INPUT OUTPUT_DIR --crop x,y,w,h --models m1,m2
tileupscale models list|add|verify
tileupscale serve [--host 127.0.0.1] [--port 8787]
tileupscale mcp
```

## Common options

| Flag | Default | Notes |
| --- | --- | --- |
| `--scale`, `-s` | — | Mutually exclusive with `--target-size` |
| `--target-size`, `-t` | — | Long edge px |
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

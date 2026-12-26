# Hardware support

What tileupscale has been run on, and what has not been tried. Nothing here is a guarantee: if your machine is
missing, `tileupscale doctor` tells you what it found and what to change.

## Measured

| Machine | Backend | Model | Result | Wall time |
|---|---|---|---|---|
| Windows 11, Intel Core Ultra 7 155H (22 threads), 64 GB RAM, no GPU used | PyTorch 2.15 (CPU build) | `4x-spanx4-ch48` (`--fast`) | 1024 x 683 to 4096 x 2732 (4x) | 65 s |
| same | PyTorch 2.15 (CPU build) | `RealESRGAN_x4plus` | 512 x 341 to 2048 x 1364 (4x) | 226 s |
| NVIDIA RTX 1000 Ada Laptop, 6 GB | PyTorch, CUDA | `RealESRGAN_x4plus`, full / half precision | 480 x 360 to 1920 x 1440 (4x) | 4.8 s / 2.9 s (upscale only) |

Method for the CPU rows: `tileupscale in.png out.png --scale 4 --cpu [--fast]` timed with the shell, one run each, on 2026-12-19. The
time includes interpreter start-up and model loading. The source is a downscaled crop of `docs/assets/hero.jpg`.

## Run, but not timed here

- **NVIDIA GPUs.** The tiled GPU path and the memory presets (`--gpu 2gb` to `80gb`) are implemented.
  Only the one small GPU run above is timed (2026-12-22, inside the program, on a shared machine). The README claim of a 48-megapixel result on a 6 GB card comes from
  earlier maintainer runs and was not repeated for this page.
- **Windows desktop build (ONNX Runtime).** Tested on Windows 11 only.

## Not tested

- macOS and Apple silicon (`--device mps` exists in the code but has not been run by the maintainer).
- Linux, AMD GPUs (ROCm) and Intel GPUs.
- Machines with less than 8 GB of RAM.

Reports from other machines are welcome: open an issue with the output of `tileupscale doctor` and the command you
ran, and we will add it here.

## Rules of thumb

- A smaller tile costs only speed, never quality; overlapping tiles are blended either way.
- Output is limited to about 200 megapixels. `tileupscale in.png out.png --dry-run` and the MCP tool `estimate_upscale` check this
  and the time before you start, and write nothing.
- No GPU: use `--fast` (SPAN). It is the comfortable choice on a CPU.

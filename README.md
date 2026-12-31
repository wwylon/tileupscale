# tileupscale

[![CI](https://github.com/wwylon/tileupscale/actions/workflows/ci.yml/badge.svg)](https://github.com/wwylon/tileupscale/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/wwylon/tileupscale)](https://github.com/wwylon/tileupscale/releases)
[![PyPI](https://img.shields.io/pypi/v/tileupscale)](https://pypi.org/project/tileupscale/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![tileupscale MCP server](https://glama.ai/mcp/servers/wwylon/tileupscale/badges/score.svg)](https://glama.ai/mcp/servers/wwylon/tileupscale)

**The size you need. Your own GPU, or none. No cloud.**

Up to x32 and beyond · 48 megapixels on a 6 GB card · output to about 200 megapixels · works offline once a model is downloaded

**Local AI image upscaler for photos, art and scans. It is also an MCP server your AI agent can call. No account, no cloud: your pictures never leave your machine.**

[Download](#download) · [Try it in the browser](https://huggingface.co/spaces/wwylon/tileupscale) · [Models](#models) · [Use with AI agents](#use-with-ai-agents) · [Docs](#documentation) · [tileupscale.dev](https://tileupscale.dev/)

![Detail crops x8: source crop, bicubic, tileupscale](https://raw.githubusercontent.com/wwylon/tileupscale/main/docs/assets/compare-x8.png)

<sub>Each panel is source crop, then bicubic, then tileupscale, from the SPAN model on a 6 GB GPU. The teal "display x2" is only a nearest-neighbour zoom of the view.</sub>

<details>
<summary>The same pictures at x16 and x32</summary>

![Detail crops x16: source crop, bicubic, tileupscale](https://raw.githubusercontent.com/wwylon/tileupscale/main/docs/assets/compare-x16.png)

![Detail crops x32: source crop, bicubic, tileupscale](https://raw.githubusercontent.com/wwylon/tileupscale/main/docs/assets/compare-x32.png)

At these sizes the model invents plausible detail; it cannot recover what the source never held.

</details>

## Try it online first

**[Open the live demo on Hugging Face](https://huggingface.co/spaces/wwylon/tileupscale)**: the same web app, in your browser, with nothing to install. Drop in an image up to 4 megapixels, pick one of four models (the fast `4x-spanx4-ch48`, `RealESRGAN_x4plus`, the anime model, or `realesr-general-wdn-x4v3`) and download the result, up to 8192 px and 8x. A first visit opens with an example already upscaled.

It is a demo on shared hardware (ZeroGPU, with a daily GPU-time limit per visitor), so some features are switched off: adding models, comparison, benchmark, pause and resume, ZIP download. For big files, your own models and no uploads at all, [install it](#download).

## Why tileupscale

- **Big outputs on small GPUs:** a 48-megapixel result (8000x6000) runs on a 6 GB card. Tiles overlap and are feather-blended, and the result stays within 5/255 of a single pass.
- **Exact sizes:** `--scale 3.5`, `--target-size 8000`, or a print size such as `60x90cm` at 300 dpi. Output up to about 200 megapixels, BigTIFF when needed.
- **Works without a GPU:** CPU mode and the fast SPAN model are first-class.
- **Agent-ready:** an MCP server with `inspect_image`, `estimate_upscale` and background jobs you can poll and cancel.
- **Private:** no telemetry, no uploads. It goes online only to download models and, when you ask, to check for updates. The Windows desktop app draws its window with Microsoft Edge WebView2, which contacts Microsoft on its own for settings and updates; for a run without that, use the CLI, or `tileupscale serve` with your own browser.

## How the tiles work

A large image does not fit in GPU memory at once, so it is cut into tiles that overlap by 32 pixels. Each tile is upscaled alone, and in the overlap one tile fades into the next, so there is no hard edge where they meet. Finished rows go to disk, which keeps memory use low. For big factors the 4x model runs again on its own result, and a last resize lands on the exact size you asked for.

## Download

| You want | Get it | Notes |
|---|---|---|
| Windows app, no Python | `tileupscale-*-windows-setup-slim.exe` or `-portable-slim.zip` from [Releases](https://github.com/wwylon/tileupscale/releases) | PyTorch-free build (ONNX Runtime); fetches the fast SPAN model on first use. Not code-signed yet: choose More info, then Run anyway. |
| Any system, full feature set | `pip install tileupscale` or `pipx install tileupscale` | Pulls PyTorch (large, slow first install). |
| Agents, no install step | `uvx tileupscale mcp` | See [Use with AI agents](#use-with-ai-agents). |
| Try it first | [Hugging Face Space](https://huggingface.co/spaces/wwylon/tileupscale) | Small demo on shared hardware. |

```bash
pip install tileupscale
tileupscale setup           # download the default model, check the GPU
```

<!-- mcp-name: io.github.wwylon/tileupscale -->

**First win, pick a surface:**

| CLI | Web UI | MCP (agents) |
|---|---|---|
| `tileupscale in.png out.png --scale 4` | `tileupscale serve` then http://127.0.0.1:8787/en/ | `tileupscale mcp` (stdio) |

```bash
tileupscale input.png output.png --scale 4 --cpu
tileupscale serve                    # http://127.0.0.1:8787/en/
tileupscale batch ./in ./out --scale 4
tileupscale watch ./in ./out --scale 4   # poll for new files
```

Build from source: [docs/develop.md](docs/develop.md).

> Package, import and command are all `tileupscale`. The old `upscale` command and `import upscale` still work but are deprecated.

## Models

Models are not bundled: each downloads from its publisher on first use and is checked against a pinned SHA-256. They keep their own licences, see [docs/model-licensing.md](docs/model-licensing.md). `tileupscale suggest in.png` picks one for an image.

| Model | Best for |
|---|---|
| `RealESRGAN_x4plus` (default) | Photos, general purpose |
| `realesr-general-wdn-x4v3` | Noisy or compressed photos |
| `RealESRGAN_x4plus_anime_6B` | Anime, drawings, illustration |
| `4x-spanx4-ch48` (`--fast`) | Fast and light; good on CPU and small GPUs |
| `4xNomosUni_span_multijpg` | JPEG-compressed photos, fast |
| `HAT-Real_GAN_sharper` | Highest fidelity; slow and heavy |

More (UltraSharp, ClearReality, Real-ESRGAN variants) in `tileupscale models list`; your own via `tileupscale models add`.

## Tested on

| Machine | Model | Result | Time (whole command) |
|---|---|---|---|
| Windows 11, Intel Core Ultra 7 155H (22 threads), 64 GB RAM, **CPU only** | `4x-spanx4-ch48` (`--fast`) | 1024 x 683 to 4096 x 2732 (4x) | 65 s |
| same | `RealESRGAN_x4plus` | 512 x 341 to 2048 x 1364 (4x) | 226 s |
| NVIDIA RTX 1000 Ada Laptop, 6 GB | `RealESRGAN_x4plus`, half precision (automatic on RTX) | 480 x 360 to 1920 x 1440 (4x) | 2.9 s for the upscale itself (4.8 s in full precision) |
| macOS (Apple silicon), Linux, AMD GPUs | | not measured | |

CPU times are wall clock for one command, including start-up and loading the model, on one run each. The GPU row was timed inside the program on 2026-12-22, on a shared machine, so the rows are not directly comparable.

Full notes and what has not been measured: [docs/hardware-support.md](docs/hardware-support.md).

## Web UI

![Simple web UI](https://raw.githubusercontent.com/wwylon/tileupscale/main/docs/assets/ui-simple.png)

`tileupscale serve` opens Simple view at `http://127.0.0.1:8787/en/` (Advanced + Models one click away).

## First win

```bash
tileupscale input.png output.png --scale 4 --cpu
tileupscale models list
tileupscale suggest input.png
tileupscale compare input.png --scale 4
tileupscale mcp
```

Use `--target-size 8000` for a target long edge, drop `--cpu` for GPU, `--fast` for SPAN. Models download on first use and are hash-verified.

## GPU presets — or no GPU at all

`--gpu PRESET` picks tile size, fp16 and device for your card; `tileupscale presets gpus` lists them and marks the one that fits your machine. Explicit `--tile` / `--device` / `--half` still win. In the Web UI it is **Advanced › More › GPU memory preset**.

| Preset | Tile | Typical cards |
|---|---|---|
| `cpu` | 256 | No GPU |
| `2gb` | 320 | Entry laptop GPUs (SPAN recommended) |
| `4gb` | 576 | GTX 1650 class |
| `6gb` | 704 | RTX 2060 / 3060 Laptop |
| `8gb` | 832 | RTX 3060 Ti / 4060 |
| `12gb` | 1088 | RTX 3060 12 GB / 4070 |
| `16gb` | 1216 | RTX 4080 / A4000 |
| `24gb` | 1536 | RTX 3090 / 4090 |
| `48gb` / `80gb` | 2048 | RTX A6000 / L40, A100 / H100 |

Also `3gb`, `10gb` and `32gb`. A smaller tile only costs speed, never quality: overlapping tiles are feather-blended either way.

**No GPU?** tileupscale still works on the CPU, just much slower (minutes per image instead of seconds). `--fast` (SPAN) is the comfortable choice there.

From a clone: `pip install -e .` or `pip install "git+https://github.com/wwylon/tileupscale.git"`.

## Highlights

- Exact scale (`--scale`) or target long edge (`--target-size`); chained 4× passes + exact finish
- Seam-free feather-blended tiles; VRAM-aware tile size; memmap / between-pass spill; strip resume
- Output budget ~200 megapixels; BigTIFF when long edge needs it
- Formats: PNG, JPEG, WebP, TIFF/BigTIFF, BMP, TGA, PSD/PSB, JPEG 2000; `--seamless` for tileable textures
- CLI (`batch` / `watch`), local web UI (`tileupscale serve`), MCP; no telemetry

## Use with AI agents

`tileupscale mcp` is a stdio MCP server. Register it with your client, for example Claude Desktop or Cursor (`mcpServers` in the client's JSON config):

```json
{ "mcpServers": { "tileupscale": { "command": "tileupscale", "args": ["mcp"] } } }
```

Without installing first: `"command": "uvx", "args": ["tileupscale", "mcp"]`. In Claude Code: `claude mcp add tileupscale -- tileupscale mcp`. An [agent skill](https://github.com/wwylon/tileupscale/blob/main/skills/tileupscale/SKILL.md) tells a model how to use the tools (inspect, estimate, start a background job, poll).

## Library

```python
from tileupscale import UpscaleConfig, execute

execute(UpscaleConfig(input="in.png", output="out.png", scale=4, cpu=True))
```

## Documentation

- [CLI reference](docs/cli.md)
- [HTTP and MCP API](docs/api.md)
- [Model licensing](docs/model-licensing.md) · [Hardware and timings](docs/hardware-support.md)
- [Development, desktop build, layout](docs/develop.md)
- [Android skeleton](docs/android.md)

## Tests

```bash
uv sync --locked --extra dev --extra server --extra mcp
uv run ruff check tileupscale upscale tests
uv run mypy --follow-imports=silent tileupscale
uv run pytest -q
uv run python scripts/cpu_smoke.py
```

MIT licensed. See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

Made by [wwylon](https://wwylon.com/).

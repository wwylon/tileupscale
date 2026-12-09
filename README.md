# tileupscale

[![CI](https://github.com/wwylon/tileupscale/actions/workflows/ci.yml/badge.svg)](https://github.com/wwylon/tileupscale/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/wwylon/tileupscale)](https://github.com/wwylon/tileupscale/releases)
[![PyPI](https://img.shields.io/pypi/v/tileupscale)](https://pypi.org/project/tileupscale/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![tileupscale MCP server](https://glama.ai/mcp/servers/wwylon/tileupscale/badges/score.svg)](https://glama.ai/mcp/servers/wwylon/tileupscale)

**Upscale images to 16K+ & BigTIFF locally. A 48-megapixel result (8000x6000) runs on a 6 GB GPU, and tiles blend to within 5/255 of a single pass. No cloud uploads.**

`tileupscale` is a local AI upscaler & MCP server: multi-pass Real-ESRGAN / HAT / SPAN (via [spandrel](https://github.com/chaiNNer-org/spandrel)) with VRAM-safe feather-blended tiles, seamless texture wrap, strip checkpoints, and crop comparison. Preserve alpha, export BigTIFF, and run from the **CLI**, Python, a local **Web UI**, or **MCP**. Nothing leaves your machine except the one-time model download.

Homepage: [tileupscale.dev](https://tileupscale.dev/)

![tileupscale hero](https://raw.githubusercontent.com/wwylon/tileupscale/main/docs/assets/hero.jpg)

![tileupscale brand](https://raw.githubusercontent.com/wwylon/tileupscale/main/docs/assets/brand-wordmark.jpg)

## Install

```bash
pip install tileupscale     # CLI, web UI and MCP server; or: pipx install tileupscale
tileupscale setup           # download the default model, check the GPU
```

**First win, pick a surface:**

| CLI | Web UI | MCP (agents) |
|---|---|---|
| `tileupscale in.png out.png --scale 4` | `tileupscale serve` → http://127.0.0.1:8787/en/ | `tileupscale mcp` (stdio) |

<!-- mcp-name: io.github.wwylon/tileupscale -->

```bash
tileupscale input.png output.png --scale 4 --cpu
tileupscale serve                    # http://127.0.0.1:8787/en/
tileupscale batch ./in ./out --scale 4
tileupscale watch ./in ./out --scale 4   # poll for new files
```

The pip install pulls PyTorch (large, slow first install). A PyTorch-free Windows desktop build (ONNX Runtime) is on [Releases](https://github.com/wwylon/tileupscale/releases) (`*-windows-setup-slim.exe` / portable zip); it downloads the SPAN model on first use. Build from source: [docs/develop.md](docs/develop.md).

> Package, import and command are all `tileupscale`. The old `upscale` command and `import upscale` still work but are deprecated.

## Proof — detail crops

Each panel is three columns: **source crop** → **bicubic** → **tileupscale** (two detail rows). Teal **display ×2** is nearest-neighbor view zoom only. Higher scales use smaller crops (96 → 48 → 24 px). Model **`4x-spanx4-ch48`** (SPAN) — fits a **6 GB** GPU with tiled inference.

![Detail crops ×8](https://raw.githubusercontent.com/wwylon/tileupscale/main/docs/assets/compare-x8.png)

![Detail crops ×16](https://raw.githubusercontent.com/wwylon/tileupscale/main/docs/assets/compare-x16.png)

![Detail crops ×32](https://raw.githubusercontent.com/wwylon/tileupscale/main/docs/assets/compare-x32.png)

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
- [Development, desktop build, layout](docs/develop.md)
- [Android skeleton](docs/android.md)

## Tests

```bash
uv sync --locked --extra dev --extra server --extra mcp
uv run ruff check upscale tests
uv run mypy --follow-imports=silent upscale/schema.py upscale/job_prep.py upscale/config.py upscale/naming.py upscale/api
uv run pytest -q
uv run python scripts/cpu_smoke.py
```

MIT licensed. See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

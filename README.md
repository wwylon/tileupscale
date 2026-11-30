# tileupscale

[![CI](https://github.com/wwylon/upscale/actions/workflows/ci.yml/badge.svg)](https://github.com/wwylon/upscale/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/wwylon/upscale)](https://github.com/wwylon/upscale/releases)
[![PyPI](https://img.shields.io/pypi/v/tileupscale)](https://pypi.org/project/tileupscale/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Seam-free tiled AI upscale on your machine—to any target scale up to ~200 megapixels—with built-in classical and model compare. Chains Real-ESRGAN passes (via [spandrel](https://github.com/chaiNNer-org/spandrel)); overlapping tiles are feather-blended. Runs on CPU or an NVIDIA GPU; nothing leaves your machine except the one-time model download.

Homepage: [tileupscale.dev](https://tileupscale.dev/)

![tileupscale hero](docs/assets/hero.jpg)

![Detail crops ×8: source vs bicubic vs tileupscale (display ×2 nearest)](https://raw.githubusercontent.com/wwylon/upscale/main/docs/assets/compare-x8.png)

![Detail crops ×16](https://raw.githubusercontent.com/wwylon/upscale/main/docs/assets/compare-x16.png)

![Detail crops ×32](https://raw.githubusercontent.com/wwylon/upscale/main/docs/assets/compare-x32.png)

Compare panels use model **`4x-spanx4-ch48`** (SPAN) — light enough for a **6 GB** GPU (tiled inference).

> PyPI distribution **tileupscale**. Import and command stay `upscale`. Not related to other projects named "upscaler" on GitHub or PyPI.

## Install

```bash
pip install tileupscale
pip install "tileupscale[server]"   # web UI + job API
pip install "tileupscale[mcp]"      # MCP tools for agents
# or: pipx install tileupscale
```

The pip install pulls PyTorch (large, slow first install). A PyTorch-free build exists only as the Windows desktop app (ONNX Runtime); see [docs/develop.md](docs/develop.md).

From a clone:

```bash
pip install -e .
pip install -e ".[server,mcp]"
# tip without cloning: pip install "git+https://github.com/wwylon/upscale.git"
```

## First win

```bash
upscale upscale input.png output.png --scale 4 --cpu
```

Use `--target-size 8000` for a target long edge instead of a factor, drop `--cpu` to use the GPU, and `--fast` for the quick SPAN model. Models download on first use and are hash-verified.

```bash
upscale models list              # built-in models
upscale suggest input.png        # heuristic model pick
upscale serve                    # local web UI at http://127.0.0.1:8787/en/
upscale mcp                      # MCP tools over stdio
```

Equivalent module form: `python -m upscale upscale ...`

## Highlights

- Exact scale (`--scale`) or target long edge (`--target-size`); chained 4× passes + exact finish
- Seam-free feather-blended tiles; VRAM-aware tile size; memmap / between-pass spill; strip resume
- Output budget ~200 megapixels (e.g. ~14k×14k square); BigTIFF when long edge needs it
- Formats: PNG, JPEG, WebP, TIFF/BigTIFF, BMP, TGA, PSD/PSB, JPEG 2000
- `upscale compare` / suggest / estimate — neural models and classical (bicubic, Lanczos, …)
- CLI, local web UI (`upscale serve`), MCP; no telemetry

## Library

```python
from upscale import UpscaleConfig, execute

execute(UpscaleConfig(input="in.png", output="out.png", scale=4, cpu=True))
```

## Documentation

- [CLI reference](docs/cli.md)
- [HTTP and MCP API](docs/api.md)
- [Development, desktop build, layout](docs/develop.md)
- [Android skeleton](docs/android.md)

## Tests

Local gate (also in [CONTRIBUTING.md](CONTRIBUTING.md) / `publish.manifest.yaml`):

```bash
uv sync --locked --extra dev --extra server --extra mcp
uv run ruff check upscale tests
uv run mypy --follow-imports=silent upscale/schema.py upscale/job_prep.py upscale/config.py upscale/naming.py upscale/api
uv run pytest -q
uv run python scripts/cpu_smoke.py
```

GitHub Actions are disabled to save minutes; run the gate locally (or `workflow_dispatch` if re-enabled) before publish.

MIT licensed. See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## Verify

```bash
uv run pytest -q
```

Or: python -m manager verify upscale --tier prereq. Contract: [project.manifest.yaml](project.manifest.yaml).


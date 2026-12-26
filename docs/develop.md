# Upscale — developer notes

## Process (Definition of Done)

The canonical local gate is the `verify` list in `publish.manifest.yaml`. Run it before calling a phase done, and keep `docs/help` updated (EN + PL where user-facing). Commit (`phase-N: …`) before the next phase.

```text
uv sync --locked --extra dev --extra server --extra mcp
uv run ruff check upscale tests
uv run mypy --follow-imports=silent upscale/schema.py upscale/job_prep.py upscale/config.py upscale/naming.py upscale/api
uv run upscale --help
uv run pytest -q
uv run python scripts/cpu_smoke.py
```

## Layout

- `upscale/` — engine, schema, CLI, server, MCP (engine must not import UI)
- `ui/` — static web app
- `desktop/` — pywebview launcher + installers
- `android/` — Kotlin + NCNN
- `docs/help/` — canonical help for web, desktop, Android, MCP
- `locales/` — web UI string catalogues (`en.json` source, `pl.json`); see Localization below


**QA marker locale (`en-XX`).** `/en-XX/` (or `?lang=en-XX`) shows every catalogued string as `X`s, so
any readable English left on screen is hardcoded or missing a key. It is reachable
only from the URL, is not in the language picker, and is never saved as your
choice (it stays for the current tab; picking a language clears it). Regenerate
`locales/en-XX.json` after adding keys: `llm-localize pseudo upscale --locale en-XX`.

## Localization (web UI)

All four pages (`index`, `simple`, `library`, `cli`) and the scripts in `ui/bridge/` read their
user-visible text from one flat catalogue: `locales/en.json` (English source, key → ICU message) and
`locales/pl.json`, served at `/api/locales/{code}`. The runtime is `ui/i18n.js`, loaded before `support.js`.

- JS: `i18n.t('area.key')` / `i18n.t('area.key', {n, name})` — literal key, ICU placeholders and plurals
  (`{n, plural, one {# image} other {# images}}`), never string concatenation. `this.L(key)` in
  `index.html` is a thin alias.
- Templates: keep the English text in the markup and add `data-i18n="key"` (or
  `data-i18n-title` / `-placeholder` / `-aria-label` / `-alt`). Wrap text that sits next to a
  `{{ binding }}` in its own `<span data-i18n>`; non-English locales patch keyed nodes as React inserts them.
- Locale: `/{code}/page.html` prefix, then `?lang=`, cookie / localStorage `upscale_lang`. The picker
  (Settings on Advanced, header select elsewhere) calls `i18n.setLocale(code)`, which reloads.
- Stay literal: model ids, formats/codecs, CLI flags and commands, units, language endonyms.
- New Polish comes from llm-localize (`.llm-localize.toml` consumer), not hand edits.
  `tests/test_locales.py` checks every key used under `ui/` exists in `en.json`, `pl.json` ⊆ `en.json`,
  and that inline English equals the catalogue.

## Web page scripts

`ui/backend-bridge.js` only starts the page. The code is in `ui/bridge/`, loaded in this order by every page:
`core` (helpers, server error texts, settings mapping), `system` (device, models, estimates), `workspace`
(save and restore), `run` (upload, follow, batch, cancel), `resume`, `compare`, `panel` (Jobs window).
Files share `window.__UpscaleBridge` (`B.name`); methods the pages call go into `B.actions`, which is
`window.UpscaleBackend`. `tests/test_ui_bridge.py` loads them in Node and checks page, scripts and server together.

## Run

Use the `verify` gate above (`uv sync --locked --extra dev --extra server --extra mcp`, then ruff, mypy, `upscale --help`, pytest, and `scripts/cpu_smoke.py`). `pip install -e ".[dev,server,mcp]"` still installs the same extras when uv is not in use.

## UI entry

- **Preferred:** `tileupscale serve` (design UI in `ui/` + FastAPI).
- **`tileupscale ui`** redirects to `serve` (port 8787 when the Gradio default 7860 is left unchanged). Pass `--gradio` for the deprecated Gradio UI; it will be removed in a later release.
- **Desktop shell** opens `/{locale}/` from the `upscale_lang` cookie / system preference (falls back to `en`).

## No Babel

The UI has no `.jsx` files, so the 3 MB `ui/vendor/babel.min.js` was removed. `ui/support.js` still knows its path and would ask for it only if a page loaded a JSX component; a design sync that adds one must bring the file back.

## Packaging / smoke

See [desktop/SMOKE.md](../desktop/SMOKE.md) for the desktop smoke checklist.

## Python versions

This project supports Python 3.11+ (CI runs on 3.11). Other projects by the same author may require newer Python; there is no shared policy, and each repo states its own minimum in `pyproject.toml`.

## Serve security

Default bind is `127.0.0.1`. Binding a non-loopback host requires `UPSCALE_ALLOW_REMOTE=1` and still exposes unauthenticated job upload, model URL fetch, and job files — trusted LAN only; prefer a reverse proxy with auth for anything else.

Model registry names are confined (`A-Za-z0-9._-`); downloads must be `https://` to an allowlisted host. Output `name_pattern` values are basename-sanitized under the output directory.

## Torch vs ONNX

| Feature | Torch | ONNX (slim) |
|---------|-------|-------------|
| Auto tile | VRAM heuristic | RAM heuristic |
| DNI / blend models | Yes | Ignored (warn) |
| SR alpha | Opt-in `--sr-alpha` | Lanczos alpha only |
| Checkpoint resume | Yes (explicit flag) | Yes |

## MCP subset

MCP stdio tools cover upscale/batch/compare models/list/add/system/help/cancel. Filters, crop, presets, estimate, zip, and full job SSE stay on REST — intentional, not a parity bug.


## Desktop (Windows) — small download (ONNX)

Shippable Windows builds **do not include PyTorch**. The app uses ONNX Runtime; export models once on a Torch machine.

**Dev (Python + Torch):**

```bash
pip install -e ".[desktop,server]"
set UPSCALE_BACKEND=onnx
py -3 scripts/export_onnx.py 4x-spanx4-ch48
py -3 desktop/app.py
```

**Release build (slim, no Torch in the bundle):**

```powershell
.\desktop\build_windows_slim.ps1 -Python build\venv-slim\Scripts\python.exe
```

The packages of that Python are what ships. Make the environment from `uv.lock`, so the build gets the locked security updates and no PyTorch:

```bash
uv export --frozen --no-hashes --no-emit-project --extra desktop --extra slim --extra vectorize | grep -vE "^(torch|torchvision|spandrel|nvidia|cuda|triton|sympy|networkx|mpmath)" > build/slim-req.txt
uv venv --python 3.12 build/venv-slim
uv pip install --python build/venv-slim/Scripts/python.exe --no-deps -r build/slim-req.txt
uv pip install --python build/venv-slim/Scripts/python.exe pyinstaller
```

Without `-Python` it uses `py -3` and whatever is installed there.

Produces `desktop\Output\Upscale-Setup-slim.exe` and/or `Upscale-portable-slim.zip` — target tens–low hundreds of MB, not multi‑GB.  
Place `*.onnx` in `%LOCALAPPDATA%\Upscale\models` (or export there).  

`.\desktop\build_windows.ps1` (Torch onedir) is **dev-only** and must not be published as the user download.

macOS packaging is postponed (`desktop/MAC_SMOKE.md`).

## Module map (detail)

- `tileupscale/cli.py` — Click entry
- `tileupscale/engine.py` — one run path for all backends; a backend only supplies a loader
- `tileupscale/planning.py` — size, memory, disk and time estimates for CLI, MCP and API
- `tileupscale/rows.py` — resizing and filters in row bands (low memory)
- `tileupscale/worker.py` — the job thread used by the web and MCP servers
- `tileupscale/server.py` — FastAPI app shell + job worker; routers under `upscale/api/`
- `tileupscale/api/media_routes.py` — `/api/estimate`, `/api/decode-preview`, `/api/preflight`
- `tileupscale/mcp_server.py` — MCP stdio tools
- `tileupscale/alpha_policy.py`, `memmap_util.py`, `weight_blend.py` — shared helpers
- `tileupscale/suggest.py`, `presets.py`, `benchmark.py` — helpers
- `tileupscale/checkpoint.py`, `quality.py` — resume/QA foundations
- `tileupscale/pipeline.py` — pass loop, disk intermediates
- `tileupscale/tiling.py` — feather-blended tiles
- `tileupscale/models.py` — registry, download + hash verify
- `tileupscale/web.py` — Gradio (legacy; `--gradio` only)
- `scripts/bump_version.py`, `bench.py`, `test_parallel.py` — set the version everywhere, measure speed and memory, run the tests in parallel
- `desktop/` — pywebview shell
- `android/` — mobile skeleton
- `models/` — downloaded weights (gitignored)

See also [docs/help/backends.md](help/backends.md) for Torch vs ONNX feature parity.

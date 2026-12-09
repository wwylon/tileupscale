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

All four pages (`index`, `simple`, `library`, `cli`) and `ui/bridge/core.js` / `backend-bridge.js` read their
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

## Run

Use the `verify` gate above (`uv sync --locked --extra dev --extra server --extra mcp`, then ruff, mypy, `upscale --help`, pytest, and `scripts/cpu_smoke.py`). `pip install -e ".[dev,server,mcp]"` still installs the same extras when uv is not in use.

## UI entry

- **Preferred:** `tileupscale serve` (design UI in `ui/` + FastAPI).
- **`tileupscale ui`** redirects to `serve` (port 8787 when the Gradio default 7860 is left unchanged). Pass `--gradio` for the deprecated Gradio UI.
- **Desktop shell** opens `/{locale}/` from the `upscale_lang` cookie / system preference (falls back to `en`).

## Vendored Babel (large file on purpose)

`ui/vendor/babel.min.js` is ~3 MB (`@babel/standalone`). The web UI ships a few `.jsx` bridge files and compiles them in the browser at load time (`ui/support.js`), with this local copy as the offline/CDN-fallback so `tileupscale serve` works without network. That is why the repo has a vendored file above 2 MB. A future build step that precompiles JSX would remove the need to ship it; until then, leave the file in place and do not strip it from the public export.

## Packaging / smoke

See [desktop/SMOKE.md](../desktop/SMOKE.md) for the desktop smoke checklist.

## Python versions

This project supports Python 3.10+ (CI runs on 3.11). Other projects by the same author may require newer Python; there is no shared policy, and each repo states its own minimum in `pyproject.toml`.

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
.\desktop\build_windows_slim.ps1
```

Produces `desktop\Output\Upscale-Setup-slim.exe` and/or `Upscale-portable-slim.zip` — target tens–low hundreds of MB, not multi‑GB.  
Place `*.onnx` in `%LOCALAPPDATA%\Upscale\models` (or export there).  

`.\desktop\build_windows.ps1` (Torch onedir) is **dev-only** and must not be published as the user download.

macOS packaging is postponed (`desktop/MAC_SMOKE.md`).

## Module map (detail)

- `tileupscale/cli.py` — Click entry
- `tileupscale/engine.py` — shared run path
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
- `desktop/` — pywebview shell
- `android/` — mobile skeleton
- `models/` — downloaded weights (gitignored)

See also [docs/help/backends.md](help/backends.md) for Torch vs ONNX feature parity.

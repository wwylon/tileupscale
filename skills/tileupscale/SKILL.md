---
name: tileupscale
description: Upscale images locally with the tileupscale MCP server (tools such as inspect_image, estimate_upscale, start_upscale, job_status). Use when the user wants a bigger, print-ready or sharper image, an image to 4K/8K/16K, a result for a given print size, or a comparison of upscaling models. Nothing is uploaded; everything runs on this machine.
---

# Upscaling with tileupscale

Set-up: `pip install tileupscale`, then register the MCP server with command `tileupscale` and argument `mcp` (or `uvx tileupscale mcp`). Models download on first use.

## Standard flow

1. **Look first.** `inspect_image(input_path)` gives size, megapixels, print sizes at 72/150/300/600 DPI, the image kind and a suggested model. For a quick device check call `system_info`; for a full health report call `doctor`.
2. **Estimate.** `estimate_upscale(input_path, scale=… | target_size=… | print_size="60x90cm", dpi=300)` is a dry run: output size, number of passes, time range, and whether disk and memory are enough. Nothing is written. Do this before any large job.
3. **Run in the background.** `start_upscale(...)` returns a `job_id` at once. Poll `job_status(job_id)` every 5 to 10 seconds until `state` is `done`, `error` or `cancelled`. `pct`, `message` and `eta_s` show progress. `cancel_job(job_id)` stops a queued or running job.
4. **Check the result.** The `output` path is in the final status. Report its size and location to the user.

Use the blocking `upscale_image` only for small images (a few megapixels) or when the client cannot poll. `batch_upscale(input_dir, output_dir)` handles a folder; it never overwrites a source file.

## Choosing a model

- Photos: `RealESRGAN_x4plus` (default).
- Drawings, anime, flat colour: `RealESRGAN_x4plus_anime_6B`.
- Noisy or compressed sources: `realesr-general-wdn-x4v3`.
- Fast or no GPU: `4x-spanx4-ch48` (SPAN).
- Unsure: `inspect_image` suggests one; `compare_models(input_path, output_dir, crop="x,y,w,h", models="a,b")` renders a crop with each model and returns a contact sheet. Compare on a crop, not the whole image.

`list_models` shows what is installed; `add_model(name, url_or_path)` registers another one.

## Rules of thumb

- Output budget is about 200 megapixels; the estimate says so when a target is too big.
- Scales above 4x run several passes, so time grows quickly. Prefer a target size or print size over a bare scale.
- Pick an `output_path` that is not the input. Use `.tiff` for results over 20000 px; formats are chosen from the extension.
- Jobs run one at a time on this machine; a second `start_upscale` waits as `queued`.
- On CPU expect minutes per megapixel with the default model; suggest `4x-spanx4-ch48` first.
- Errors come back as `state: "error"` with a message. Out-of-memory is retried with smaller tiles automatically; a repeated failure means the image or scale is too large for this device.
- `get_help(topic)` returns the bundled manual; `get_help("mcp")` describes these tools.

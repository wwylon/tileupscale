# First run

1. Install: `pip install -e ".[server]"` (add `[ui]` or `[desktop]` if needed).
2. Run `tileupscale models list` — first upscale downloads weights into `models/`.
3. Try `tileupscale suggest samples/tiny.png` for a model hint.
4. Upscale: `tileupscale input.png out.png --scale 4 --cpu` on machines without CUDA.
5. Web UI: `tileupscale serve` → http://127.0.0.1:8787/en/ (opens **Simple** by default; last **Simple** / **Advanced** choice is remembered).
6. Folder automation: `tileupscale batch ./in ./out -s 4` or `tileupscale watch ./in ./out -s 4`.

Use `tileupscale presets list` for FHD/4K targets.

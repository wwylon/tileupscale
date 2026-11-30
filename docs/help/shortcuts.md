# Shortcuts

| Action | CLI |
|--------|-----|
| Single file | `tileupscale in.png out.png -s 4` |
| Batch folder | `tileupscale batch ./in ./out -s 4` |
| Watch folder | `tileupscale watch ./in ./out -s 4` |
| Fast SPAN | add `--fast` or preset `fast_4x` |
| Target 4K long edge | `--target-size 3840` or preset `4k` |
| 16-bit TIFF out | `--bit-depth 16` |
| Deep Zoom sidecar | `--export-tiles dzi` |
| Face restore | `--face-restore 0.5` |
| Model hint | `tileupscale suggest in.png` |
| Timing sample | `tileupscale benchmark in.png --device cpu` |
| Web UI | `tileupscale serve` |
| Agents | `tileupscale mcp` |

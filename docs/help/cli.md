# Command line

`tileupscale` / `python -m tileupscale` shares the same options as the UI (`upscale` remains a deprecated alias). See `docs/cli.md` for the full flag table. The UI always shows the equivalent CLI command for the current settings.

Common commands:

- Single: `tileupscale in.png out.png --scale 4`
- Folder once: `tileupscale batch ./in ./out --scale 4`
- Folder poll: `tileupscale watch ./in ./out --scale 4`
- Web UI: `tileupscale serve`
- Agents: `tileupscale mcp`

Useful flags: `--face-restore`, `--bit-depth 16`, `--export-tiles dzi`, `--seamless`, `--gpu 6gb`.

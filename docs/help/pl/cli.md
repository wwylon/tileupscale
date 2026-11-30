# Linia poleceń

`tileupscale` / `python -m tileupscale` — te same opcje co w interfejsie (`upscale` to przestarzały alias). Pełna tabela flag: `docs/cli.md`. UI zawsze pokazuje równoważne polecenie CLI.

Typowe komendy:

- Jeden plik: `tileupscale in.png out.png --scale 4`
- Folder raz: `tileupscale batch ./in ./out --scale 4`
- Polling folderu: `tileupscale watch ./in ./out --scale 4`
- Web UI: `tileupscale serve`
- Agenci: `tileupscale mcp`

Przydatne flagi: `--face-restore`, `--bit-depth 16`, `--export-tiles dzi`, `--seamless`, `--gpu 6gb`.

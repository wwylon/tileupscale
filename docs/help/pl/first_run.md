# Pierwsze uruchomienie

1. Instalacja: `pip install -e ".[server]"` (dodaj `[ui]` lub `[desktop]` w razie potrzeby).
2. `tileupscale models list` — pierwsze powiększenie pobiera wagi do `models/`.
3. `tileupscale suggest samples/tiny.png` — podpowiedź modelu.
4. `tileupscale input.png out.png --scale 4 --cpu` bez CUDA.
5. UI: `tileupscale serve` → http://127.0.0.1:8787/en/ (domyślnie **Widok prosty**; ostatni wybór prosty/zaawansowany jest zapamiętywany).
6. Folder: `tileupscale batch ./in ./out -s 4` lub `tileupscale watch ./in ./out -s 4`.

`tileupscale presets list` — cele FHD/4K.

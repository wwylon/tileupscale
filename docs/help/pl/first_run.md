# Pierwsze uruchomienie

## Python (pip)

1. Instalacja: `pip install tileupscale`, potem `tileupscale setup` (pobiera domyślny model i sprawdza GPU).
2. `tileupscale models list` — pierwsze powiększenie pobiera wagi do folderu danych użytkownika (Windows: `%LOCALAPPDATA%\Upscale\models`; zmienisz to przez `UPSCALE_MODELS_DIR`).
3. `tileupscale suggest samples/tiny.png` — podpowiedź modelu.
4. `tileupscale input.png out.png --scale 4 --cpu` bez CUDA.
5. UI: `tileupscale serve` → http://127.0.0.1:8787/en/ (domyślnie **Widok prosty**; ostatni wybór prosty/zaawansowany jest zapamiętywany).
6. Folder: `tileupscale batch ./in ./out -s 4` lub `tileupscale watch ./in ./out -s 4`.

`tileupscale presets list` — cele FHD/4K.

## Windows desktop (ONNX slim)

Bez Pythona, Torcha i Ollamy. Instalator lub zip z [Releases](https://github.com/wwylon/tileupscale/releases).

1. Pierwsze powiększenie (albo **Modele → Pobierz teraz**) pobiera `4x-spanx4-ch48.onnx` z GitHub Releases do `%LOCALAPPDATA%\Upscale\models`.
2. Albo pobierz `.onnx` ręcznie z tego samego Release i umieść w tym folderze (**Modele → Otwórz folder modeli**).
3. Skalowanie klasyczne działa bez pliku modelu.

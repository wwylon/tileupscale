# Paczka

Dodaj wiele obrazów przez upuszczenie lub wybór. Jedne ustawienia obejmują wszystkie (skala wspólna; dłuższy bok / Szer.×Wys. per obraz). Pasek pokazuje miniatury i postęp. Wyniki pobierasz osobno lub jako zip.

Paczka używa ustawień karty **Scale** (model/metoda klasyczna i filtry). Najpierw użyj **Test** na jednym obrazie, jeśli chcesz porównać modele.

**CLI:** `tileupscale batch ./in ./out --scale 4` przetwarza każdy obraz w `./in` (bez podfolderów).  
**Obserwacja folderu:** `tileupscale watch ./in ./out --scale 4` czeka na nowe pliki, pomija istniejące wyniki i kończy się na Ctrl+C. `--once` — jednorazowe przetworzenie (cron / testy).

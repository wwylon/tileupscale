# Paczka

Dodaj wiele obrazów przez upuszczenie lub wybór. Jedne ustawienia obejmują wszystkie (skala wspólna; dłuższy bok / Szer.×Wys. per obraz). Pasek pokazuje miniatury i postęp. Wyniki pobierasz osobno lub jako zip. Obrazy trafiają na lokalny serwer z wyprzedzeniem, więc praca trwa także po odświeżeniu strony.

Paczka używa ustawień karty **Scale** (model/metoda klasyczna i filtry). Najpierw użyj **Test** na jednym obrazie, jeśli chcesz porównać modele.

**Wszystkie zadania** (obok historii) pokazuje zadania oczekujące, trwające i gotowe, pozostały czas i zajęte miejsce na dysku. Można tam anulować, pobrać, otworzyć folder lub usunąć.

**CLI:** `tileupscale batch ./in ./out --scale 4` przetwarza każdy obraz w `./in` ; dodaj `--recursive`, aby objąć podfoldery.  
**Obserwacja folderu:** `tileupscale watch ./in ./out --scale 4` czeka na nowe pliki, pomija istniejące wyniki i kończy się na Ctrl+C. `--once` — jednorazowe przetworzenie (cron / testy).

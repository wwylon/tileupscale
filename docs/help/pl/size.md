# Rozmiar

Na karcie **Scale** wybierz wielkość wyniku:

- **Skala** — mnożnik szerokości i wysokości (2×, 4×, 8× lub własna).
- **Dłuższy bok** — najdłuższy bok w pikselach; drugi bok zachowuje proporcje.
- **Szer. × Wys.** — dokładny rozmiar z zablokowanymi proporcjami. W CLI i API obie liczby są użyte dosłownie, więc inne proporcje rozciągną obraz.
- **Druk**: format papieru w cm lub calach przy podanym DPI. Obraz mieści się w papierze, który obraca się razem z obrazem, a plik zapisuje tę wartość DPI. CLI: `--print-size 60x90cm --dpi 300`.

**Szkic** wykonuje jeden przebieg modelu, a resztę dopełnia zwykłym skalowaniem. Powyżej 4× jest dużo szybsza i trochę mniej ostra.

Panel zawsze pokazuje piksele wyniku, megapiksele i liczbę przebiegów modelu 4×. Rozmiar druku w cm i calach jest podany przy 72, 150, 300 i 600 DPI.

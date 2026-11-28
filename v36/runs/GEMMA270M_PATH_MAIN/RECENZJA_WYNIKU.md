# Gemma 270M L15 — niezależna recenzja wyniku porównania ścieżek

28 listopada 2026. Zatwierdzam wynik na historycznej próbie głównej B. Sprawdziłem sumy SHA-256 wszystkich 64 jednostek, kwit wyniku i zakończenie kanonicznego procesu kodem 0. Zbiór 1024 unikalnych identyfikatorów odpowiada dokładnie zaimkowym kontekstom TEST w szablonach so i when. Czas workera wyniósł 1329,86 s (22,16 min). Kwit przypisuje 1280 wywołań do 64 ukończonych partii po 20. To rachunek z partii, bez osobnego licznika wejść do modelu.

Niezależnie przypisałem rekordy do 256 bloków według identyfikatorów korpusu, po cztery rekordy na blok. Z surowych marginesów odtworzyłem RMS, względną przewagę TC i granice przedziałów z 4999 wspólnych losowań bloków. Dodatnia przewaga oznacza, że względny błąd RMS transkodera jest niższy od błędu Taylora. Ostatnia kolumna podaje zmianę tej przewagi po przejściu z cięciwy w przestrzeni po RMSNorm na interpolację residuali przed RMSNorm.

| Dawka | Względny RMS Taylor / TC na cięciwie | Względny RMS Taylor / TC przed normą | Zmiana przewagi TC [95% CI] |
|---|---:|---:|---:|
| 0,05 | 0,12096 / 1,17459 | 0,12156 / 1,15821 | +0,01698 [0,00890; 0,02550] |
| 0,5 | 1,24267 / 0,36733 | 1,24800 / 0,37206 | +0,00060 [−0,00386; 0,00558] |
| 1 | 1,29963 / 0,10115 | 1,30316 / 0,10115 | +0,00353 [0,00296; 0,00404] |

Przy dawce 0,05 Taylor wygrywa na obu ścieżkach, a TC w obu przypadkach wypada gorzej od predykcji zerowej. Przy 0,5 i 1 wygrywa TC. Każdy błąd pośredni porównuje metodę z własnym celem natywnym dla danej ścieżki. Przy pełnej podmianie margines natywny i prognoza TC są identyczne między ścieżkami w każdym rekordzie. Cała różnica przewagi w ostatnim wierszu wynika wówczas z odmiennej stycznej Taylora.

Odwrócenie rankingu utrzymuje się po zmianie ścieżki w wybranej komórce. Zakres obejmuje jeden model, warstwę, odczyt i dwa znane szablony. Bloki pochodzą z badanej wcześniej próby. Wynik nie izoluje mechanizmu progów cech ani nie ustala zachowania innych komórek.

[Wynik](result.json) · [Kwity jednostek](units/) · [Kwit kanonicznego uruchomienia](../../operations/research_launch_b1c2fe9f865f4d6fbb42ab775e932fce.json)

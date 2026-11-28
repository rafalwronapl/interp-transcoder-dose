# Recenzja wyniku B-NATCMP17 · Astra · 27.11.2026

**TEST. Przyjąć wynik.** IG4 i IG8 przy pełnej dawce mają mniejszy błąd od TC w 17/17 komórek. Każdy z tych sparowanych przedziałów kończy się poniżej zera. Wilson 95% dla każdego licznika wynosi 81,57–100%. H1 i H2 WSPARTE (małe n). HVP2 wygrywa w 5/17 (29,41%, Wilson 13,28–53,13%), przegrywa w 11, a jeden przedział obejmuje zero. H3 NIEROZSTRZYGNIĘTE. Według protokołu wsparcie wymaga dolnej granicy co najmniej 50%, a obalenie górnej poniżej 50%. Komórki dzielą modele i rekordy.

## Sparowane przedziały i wielkość efektu

Dla każdej jednostki obliczyłam RMS błędu z wektorów y podzielony przez RMS natywnej zmiany. Niezależna implementacja bootstrapu sumuje kwadraty w blokach leksykalnych, losuje 4999 razy całe bloki ze zwracaniem (seed 0) i stosuje te same indeksy dla obu metod. Wszystkie 153 zapisane przedziały (dziewięć kontrastów na komórkę) zgodne do tolerancji 1e-10. Poniżej trzy główne sparowane przedziały 95% dla różnicy względnych błędów odczytu przy c=1.

| Model, warstwa, odczyt | TC/IG4 | IG4 − TC | IG8 − TC | HVP2 − TC |
|---|---:|---:|---:|---:|
| Llama-3.2-1B L11 capital | 31.64 | [-0.1766, -0.1353] | [-0.1803, -0.1391] | [0.3507, 0.5462] |
| Llama-3.2-1B L11 pronoun | 21.39 | [-0.3487, -0.2903] | [-0.3603, -0.3021] | [0.3830, 0.5124] |
| Llama-3.2-1B L11 sva | 113.29 | [-1.2683, -1.1079] | [-1.2767, -1.1157] | [-0.5919, -0.3472] |
| Llama-3.2-1B L12 capital | 28.88 | [-0.2234, -0.1467] | [-0.2287, -0.1513] | [0.2870, 0.5014] |
| Llama-3.2-1B L12 sva | 17.04 | [-0.3502, -0.2592] | [-0.3639, -0.2742] | [1.8899, 2.3541] |
| Llama-3.2-1B L15 ioi | 68.54 | [-1.0061, -0.4112] | [-1.0170, -0.4162] | [-0.0864, 0.1683] |
| Llama-3.2-1B L15 pronoun | 163.84 | [-1.9360, -1.6262] | [-1.9447, -1.6337] | [-0.9477, -0.5403] |
| Qwen3-0.6B-Instruct L20 capital | 23.41 | [-0.6796, -0.4482] | [-0.7008, -0.4649] | [0.9728, 1.6788] |
| Qwen3-0.6B-Instruct L20 sva | 70.42 | [-0.8997, -0.7757] | [-0.9093, -0.7859] | [-0.4488, -0.0995] |
| Qwen3-0.6B-Instruct L23 capital | 44.25 | [-0.4116, -0.3025] | [-0.4182, -0.3099] | [0.1768, 0.4786] |
| gemma-2-2b L20 capital | 35.97 | [-0.2979, -0.2138] | [-0.3034, -0.2191] | [0.4393, 0.7111] |
| gemma-2-2b L20 pronoun | 15.02 | [-0.4791, -0.4202] | [-0.5045, -0.4431] | [0.8136, 1.0337] |
| gemma-2-2b L24 capital | 43.78 | [-0.8781, -0.7460] | [-0.8929, -0.7598] | [0.5069, 1.2682] |
| gemma-3-1b-pt L17 capital | 26.92 | [-0.2727, -0.2107] | [-0.2794, -0.2180] | [0.3637, 0.6220] |
| gemma-3-1b-pt L17 pronoun | 158.09 | [-0.4682, -0.4134] | [-0.4703, -0.4155] | [-0.3137, -0.2445] |
| gemma-3-270m L12 capital | 24.19 | [-0.3996, -0.2386] | [-0.4110, -0.2484] | [0.5916, 1.0603] |
| gemma-3-270m L12 pronoun | 113.50 | [-0.3322, -0.2685] | [-0.3341, -0.2706] | [-0.1955, -0.1199] |

Zakres wynosi 15,02–163,84, mediana 35,97. Dawne 25–73 opisywało pięć silnych odwróceń; szósty prespecyfikowany wyjątek dawał około 450. W nowej macierzy osiem z siedemnastu ilorazów mieści się w przedziale 25–73, a przewaga IG4 utrzymuje się we wszystkich komórkach. Warstwy są rozłączne względem dawnych sześciu, modele i materiał leksykalny są współdzielone.

## Kontrole i prognozy

- Bez Llamy IG4/IG8/HVP2 wygrywają odpowiednio w 10/10, 10/10, 3/10. W samej Llamie w 7/7, 7/7, 2/7. W obu podgrupach H1/H2 wsparte, H3 nierozstrzygnięte. Qwen IOI nie występuje w tej macierzy. W siedmiu komórkach Llamy przy c=.05 względny błąd wektorowy IG8 (1,22e-5–3,40e-5) jest niższy niż Taylora (0,0277–0,0423).
- Kontrasty opisowe: IG4 < Taylor (.05), IG4/IG8 < TC (2), IG4 < ridge (1) po 17/17. Taylor < TC (1) w 2/17, z 12 przegranymi. Prognozy 0,95/0,97/0,25 dają wyniki Brier 0,0025/0,0009/0,20956 wobec binarnego kryterium górnej granicy <0.
- Mediany z 102 jednostek, sekundy na obliczenie wektora dla 256 rekordów: native 0,24709, Taylor 0,74611, HVP2 2,23431, TC 2,95318, IG4 3,19121, IG8 6,21124. Native najszybsze w każdej ze 102 jednostek wśród sześciu mierzonych metod, z dostępnym czystym wynikiem gałęzi. Wspólne dalsze warstwy są poza pomiarem. Na Llamie f obejmuje RMSNorm.

## Zgodność wykonania i wznowienie

- Zbiór 17 kluczy odpowiada wszystkim komórkom testowalnym w B-WIDE2. Każda ma sześć dawek, każda jednostka ma 256 rekordów TEST, poprawną bramkę G1, G2/G3 i równoważność G4 (maksimum 3,72e-5 przy limicie 0,002). Współdzielone wektory native/Taylor/TC/ridge/zero oraz identyfikatory bloków są identyczne rekord po rekordzie ze wszystkimi 102 jednostkami B-WIDE2. Zamrożony run_cell wymaga 128 FIT / 256 TEST. Nowy kod Llamy różniczkuje MLP po RMSNorm na ścieżce residualnej.
- Tag freeze/B_natcmp17/20261126 wskazuje d967b13d76, zgodnie z FROZEN.json. Porównanie aktualnej treści z tagiem dla protokołu i kodu pomiarowego oraz z osobnymi tagami importów cmp.py i bwide2.py nie wykazało modyfikacji. Próg czasu 5,5 h × 1,5 faktycznie zatrzymał pierwszy bieg o 18:14 (ETA 8,64 h > 8,25 h, rc=3). Zatwierdzona zmiana operacyjna f8029e7091 obejmuje kolejkę i limit 9 h. Wznowienie o 19:46, kolejny pilot 9,87 h < 13,5 h, koniec 23:49 rc=0. Pole free_gib=1,3 w drugim PILOT.json to odczyt w trakcie procesu i nie odtwarza ilości wolnej pamięci przed startem.
- Log zawiera 102 różne wpisy zapisu, każdy raz. Dla sześciu pierwszych czasy modyfikacji odpowiadają zapisom w zarchiwizowanym komunikacie FAIL, a sześć czasów metod w każdej jednostce odpowiada zawartym tam pomiarom z dokładnością wydruku. Następnych 96 plików powstało po wznowieniu. Git nie przechowuje pre-resume wersji sześciu jednostek i nie znaleziono ich manifestu hash sprzed zatrzymania. Metadane, log i parytet wspólnych wyjść wspierają ponowne użycie, lecz nie stanowią kryptograficznego dowodu niezmienności wszystkich bajtów.
- Weryfikator ponownie liczy wszystkie liczniki, przedziały, ilorazy i mediany z jednostek. W izolowanych próbach zmiana końca zakresu 164→165 i liczby zwycięstw 5→6 w tekście dała exit 1. Podmiana jednej zapisanej dolnej granicy IG4 o 0,05 została odrzucona przy porównaniu z bootstrapem. Końcowa wersja przeszła oba etapy. Bez wywołań modeli. Ograniczenie wniosku stanowi dobór według siły sygnału natywnego i współzależność komórek, a nie dobór według siły odwrócenia w tej replikacji.

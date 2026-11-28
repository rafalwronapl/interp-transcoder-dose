# WYNIK B-WIDE Tier 3 (Llama-3.2-1B, Qwen3-0.6B) i werdykt rozszerzony T1+T2+T3

Data: 2026-11-25. Autor: Fable (niezależny przelicznik z surowych jednostek `units_T1/2/3/*.json`, własny kod, bootstrap blokowy
B = 4999, inne ziarno niż w `run.py`). Skrypt i wydruk: `docs/audyty_2026-11-25/bt3_mistral_recompute/rec.py`, `rec_out.txt`.
Recenzja: `docs/audyty_2026-11-25/RECENZJA_FABLE_BT3_MISTRAL.md`. Etykieta: TEST (aneks `ANEKS_TIER3_20261123.md`, tag `freeze/B_wide_T3/20261123`).

## 1. Wynik w jednym akapicie
Tier 3 dał 6 komórek testowalnych z 8 (Llama 4/4, Qwen 2/4). W T3: R 5/6, P 3/6, U 5/6. Łącznie T1+T2+T3 (28 komórek, 12 testowalnych):
**R 11/12 i U 11/12 — formalnie WSPARTE wg zamrożonej reguły, P 7/12 — NIEROZSTRZYGNIĘTE (4 przegrane).** Wynik R/U stoi dokładnie na
progu n = 12: usunięcie dowolnej jednej komórki testowalnej daje NIEROZSTRZYGNIĘTE (bez Llamy 7/8; bez komórki-replikacji 10/11; bez Qwena 10/10).
Werdykt pierwotny T1+T2 (prereg, warstwy z góry) pozostaje NIEROZSTRZYGNIĘTE (R 6/6, P 4/6, U 6/6, n = 6 < 12) i nie jest zastępowany.

## 2. Komórki T3 (TEST, 256 rekordów; rel. RMS błędu odczytu względem natywnego)
| komórka | mediana \|Δy\| c=1 | G1 FVU | Taylor / TC przy c=0,05 | Taylor / TC / ridge przy c=1 | wybór na FIT (0,05…2) | R | P | U |
|---|---|---|---|---|---|---|---|---|
| Llama L10 capital | 1,60 | 0,19 | 0,059 / 0,681 | 1,018 / 0,308 / 0,873 | T,T,T,TC,TC,TC | TAK | TAK | TAK |
| Llama L13 sva | 1,27 | 0,30 | 0,086 / 0,442 | 0,743 / 0,339 / 0,236 | T,T,T,r,r,TC | TAK | PRZEGRANA (ridge < TC) | TAK |
| Llama L14 ioi | 1,20 | 0,29 | 0,024 / 0,343 | 1,106 / 0,139 / 0,915 | T,T,T,TC,TC,TC | TAK | TAK | TAK |
| Llama L14 pronoun | 2,42 | 0,29 | 0,152 / 0,565 | 1,394 / 0,184 / 0,134 | T,T,TC,r,r,r | TAK | PRZEGRANA (ridge < TC) | TAK |
| Qwen L22 capital | 2,14 | 0,44 | 0,038 / 0,658 | 0,522 / 0,283 / 0,647 | T,T,T,TC,TC,TC | TAK | TAK | TAK |
| Qwen L22 ioi | 0,68 | 0,44 | 0,016 / 1,005 | 0,308 / 0,987 / 0,656 | zawsze Taylor | PRZEGRANA | PRZEGRANA | REGUŁA STAŁA |
| Qwen L22 pronoun | — | — | — | — | — | NIETESTOWALNA: G2-FIT (trafność 0,797 < 0,80) | | |
| Qwen L22 sva | — | — | — | — | — | NIETESTOWALNA: G3-FIT (mediana 0,308 < 0,5) | | |

G2/G3/G4 na TEST spełnione we wszystkich 6 (trafność 0,945–1,0; G4 ≤ 2,9e−5). Qwen ioi: transkoder w tym miejscu nie przewiduje zmiany
odczytu w ogóle (błąd ≈ predyktor zerowy przy każdej dawce ≤ 1), więc to realna przegrana R, nie brak mocy.

## 3. Werdykty (przeliczone niezależnie; 0 rozbieżności z `result_T3.json` / `result_T123.json` w klasach komórek i w rel. RMS)
| zbiór | n test. / N | R | P | U |
|---|---|---|---|---|
| T1+T2 (prereg) | 6 / 20 | 6/6 NIEROZSTRZ. | 4/6 NIEROZSTRZ. | 6/6 NIEROZSTRZ. |
| T3 osobno | 6 / 8 | 5/6 NIEROZSTRZ. | 3/6 NIEROZSTRZ. | 5/6 NIEROZSTRZ. |
| **T1+T2+T3 (rozszerzony)** | 12 / 28 | **11/12 WSPARTE** | 7/12 NIEROZSTRZ. (4 przegrane, 1 brak mocy) | **11/12 WSPARTE** |
| bez Llamy | 8 / 24 | 7/8 NIEROZSTRZ. | 5/8 NIEROZSTRZ. | 7/8 NIEROZSTRZ. |
| bez replikacji (270m pronoun) | 11 / 27 | 10/11 NIEROZSTRZ. | 6/11 NIEROZSTRZ. | 10/11 NIEROZSTRZ. |
| bez Qwena (dodatkowo, opisowo) | 10 / 24 | 10/10 NIEROZSTRZ. | 6/10 NIEROZSTRZ. | 10/10 NIEROZSTRZ. |

TAK dla R wg odczytu: capital 5 (wszystkie 5 modeli), pronoun 3, sva 2, ioi 1. 16/28 komórek nietestowalnych (14× G3 na TEST w T1/T2, 2× selekcja FIT w T3).

## 4. Zgodność z aneksem
- Kod i aneks niezmienione względem tagu zamrożenia (`git diff freeze/B_wide_T3/20261123` pusty dla tier3.py, aneksu, run.py, EXT-B).
- Wybór warstwy: `SELEKCJA_T3.json` zapisany 24.11 10:45:07, pierwszy „TEST collect” 10:55:21; wszystkie 8 wyborów = argmax mediany FIT
  wśród zamrożonych kandydatów (przeliczone); selekcja używa tylko rekordów FIT i tylko sygnału natywnego. Wybór metody na FIT (`units_T3/fit/`)
  zapisany przed TEST w każdej komórce i identyczny z `fit_rel_rms` w jednostkach.
- Uwaga porządkowa: `SELEKCJA_T3.json` i logi nie są w git (dowodem kolejności są tylko czasy plików i `log_T3.txt`) — zacommitować.

## 5. Ograniczenie Llamy (wejście TC dla dawek poza 0 i 1) — czy faworyzuje R/U
Kierunek: tak, z konstrukcji może zawyżać błąd TC przy c = 0,05–0,5 i 2, czyli działać na korzyść gałęzi „mała dawka: Taylor < TC” (R)
i reguły wybierającej Taylora przy małych dawkach (U). Przy c = 1 kierunek wejścia jest dokładny (inna jest tylko skala residualu — to działa
przeciw TC, czyli zachowawczo). Wielkość: z danych nie widać, żeby to rozstrzygało znak:
- żeby odwrócić gałąź małej dawki, błąd TC Llamy przy c = 0,05 musiałby spaść 4–14× (z 0,34–0,68 do < 0,02–0,15); górne granice CI
  (Taylor − TC) to −0,26…−0,50;
- w rodzinach z dokładnym wejściem TC (Gemma, Qwen) błąd TC przy c = 0,05 jest nie mniejszy (0,57–1,27), a FVU wektorowe TC przy c = 0,05
  to 0,73–2,29 wobec 0,28–0,64 u Llamy — Llama nie wygląda na sztucznie pogorszoną;
- wzrost błędu TC między c = 1 a c = 0,05 u Llamy (1,3–2,5×) nie jest większy niż w rodzinach z dokładnym wejściem (1,7–12×).
Wniosek: znak wyniku R/U w komórkach Llamy jest najpewniej odporny, ale wielkości efektu Llamy przy dawkach pośrednich nie są porównywalne
z resztą i nie da się tego domknąć bez dodatkowego pomiaru. Llama zostaje „słabszym dowodem”, jak w aneksie.

## 6. Co wolno napisać w artykule B
Wolno:
- wynik pierwotny (prereg, T1+T2): nierozstrzygnięty z braku mocy (6 testowalnych, wszystkie 6 z wzorem R);
- wynik rozszerzony, jawnie jako aneks dopisany po obejrzeniu T1+T2, z warstwą wybieraną na FIT: zmiana rankingu (Taylor lepszy przy małej
  dawce, TC lepszy od Taylora i zera przy pełnej) w 11 z 12 testowalnych komórek, w 4 rodzinach i 5 modelach; reguła wyboru metody wg dawki
  z FIT bije stałe reguły w 11 z 12; próg „wsparte” osiągnięty na granicy (n = 12) i zależny od komórek Llamy oraz od komórki-replikacji;
- jedną przegraną R (Qwen ioi — transkoder tam bezużyteczny) i to, że P nie jest wsparte: ridge per szablon bije TC przy pełnej dawce w 3–4 z 12.
Nie wolno:
- „reguła ogólna”, „potwierdzone w 4 rodzinach” bez zastrzeżenia progu i Llamy; „TC najlepszy przy pełnej dawce”;
- podawać 11/12 bez mianownika 28 (16 nietestowalnych) i bez zakresu: późne warstwy z silnym sygnałem odczytu, 4 szablonowe odczyty;
- traktować 12 komórek jako niezależnych (dzielą 5 modeli); porównywać liczbowo błędy TC Llamy przy dawkach pośrednich z innymi rodzinami;
- zastępować werdyktu T1+T2 rozszerzonym; pisać o prognozach prospektywnych dla T3 (nie było).

## 7. Ograniczenia
Aneks post hoc (po R 6/6 w T1+T2; OBALONE było nieosiągalne); dobór warstw niejednorodny (T1/T2 z góry, T3 z FIT); Qwen po post-treningu,
reszta bazowe; transkodery różnych szerokości i architektur (Llama ze skipem i wejściem residualnym); Qwen wnosi 1 TAK i 1 przegraną;
gemma-3-270m sva odpadła na G3 o włos (mediana 0,497) — zgodnie z regułą. P jest o jedną komórkę od progu 8/12: gemma-2 L22 sva ma
CI (TC − ridge, c = 1) [−0,109; +0,004] → brak mocy (górna granica > 0 w 20/20 ziarnach bootstrapu, 0,0005–0,0036).

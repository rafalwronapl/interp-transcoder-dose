# RECENZJA — U-RULE, kohorta K2 (Fable, niezależne przeliczenie, 2026-11-20)

**Werdykt: APPROVED_WITH_CORRECTIONS** (dotyczy K2 i stanu „K1 w toku”; K1 nieoceniane — brak danych).

Zakres: PREREG.md, predict.py, score.py, FROZEN.json, FROZEN_PRED.json, predictions_aff.json, score_aff.json, WYNIK.md, tools/waiter_u_rule.py.
Przeliczenie: `review_recompute.py` → `review_recompute.json` (bez importu score.py/predict.py, bez modeli; rangi liczone od nowa z surowych
energii E_U/E_tot/E_rand, szkoda z `ext_B_affine_20261120/result.json` TEST[dawka].y).

## 1. Przeliczenie — wszystko się zgadza

| wielkość | score_aff.json / WYNIK.md | przeliczenie |
|---|---|---|
| trafienia top-1 U | 4/6 | 4/6 |
| trafienia top-1 ‖e‖² | 4/6 | 4/6 |
| Haar-8 (200 podprzestrzeni): średnia / p95 / p-ranga | 3,575 / 4 / 0,577 | 3,575 / 4 / 0,577 (histogram: 85×3, 115×4) |
| P(≥4/6, p=1/6) | 0,0087 | 0,008702 (własna suma i scipy.binomtest) |
| P(≥5/6, p=1/4) z PREREG | 0,0046 | 0,004639 |
| advantage / werdykt K2 | false / CZĘŚCIOWO | false / CZĘŚCIOWO |
| najlepsza, prognoza U, prognoza ‖e‖² per dawka | tabela WYNIK | identyczne we wszystkich 6 dawkach |
| Spearman U / ‖e‖² per dawka | 0,26/−0,09; 0,26/−0,09; 0,60/−0,09; 0,89/−0,26; 0,94/0,43; 0,94/0,77 | identyczne (maks. różnica 2e−16; scipy.spearmanr) |
| rel_rms (wszystkie metody) | score_aff | maks. różnica 2e−16 |

Pola `pred_rank_U`, `pred_rank_tot`, `pred_best_rand` w predictions_aff.json są spójne z surowymi energiami. Liczby w prozie WYNIK.md
(0,349/0,393; 0,094/0,119; różnica 0,025–0,044; „trop: U 6/6, ‖e‖² 3/6 w top-1”, pełny porządek 6/6 vs 0/6) — potwierdzone.

## 2. Kod i zamrożenie

- **Szkoda odczytu w predict.py: nie dotykana.** Brak wywołań `ys`; nie otwiera `result.json`. Jedyny odczyt to `base` w `RB.collect`
  (logit she−he czystego przebiegu, nieużywany, to nie szkoda metody). Ridge K2 z `fit_gemma-3-270m.npz` (FIT, dopasowanie do natywnej delty,
  bez etykiet odczytu).
- **U jak `tc_u.py::fit_U`:** ten sam przepis (bloki FIT, konkatenacja natywnych delt po 6 dawkach, bez centrowania, `Vt[:8].T`).
  Kontrola liczbowa: `U_energy_frac_fit` identyczne co do bitu (0,8390710353851318); E_U z predict vs średnie `eU` z niezależnego biegu
  tc_u (tc/taylor/ridge × 6 dawek) — maks. różnica względna 6,7e−8; E_tot vs `vec_mse` tc_u — 0.
- **Ridge g2 vs `fit_stage`:** wierna replika — λ=0,01, per szablon × dawka, wejście `x/rms` z globalnym RMS dawki po obu szablonach,
  `choose_conv(CF['z'])` na FIT przed predykcjami, ten sam `ridge_fit`/`ridge_pred` z extlib. Różnica tylko techniczna (model w pamięci
  zamiast npz). Pilot gemma-2-2b: bramka FVU 0,39 < 0,50, więc `choose_conv` nie powinno zatrzymać predict.
- **vec_mse (kontrola implementacji K2):** predict vs `result.json` — różnica 0 dla wszystkich 6 metod × 6 dawek.
- **Kolejność:** sha256 PREREG/predict/score/predictions_aff zgodne z FROZEN*.json; pliki w drzewie = stan tagu. Tag `freeze/u_rule/20261120`
  (5113ed29e, 17:51:41) → start predict 17:52:05 → predictions 17:55:15 → FROZEN_PRED 17:55:46 → tag `freeze/u_rule_pred/aff/20261120`
  (5aded5a37, 17:55:49) → score_aff.json 18:00:44. Zamrożenie poprzedza score. `result_gemma-2-2b.json` i `predictions_g2.json` nie
  istnieją — K1 pozostaje ślepe.

## 3. Uwagi (do poprawy)

**U1 (istotna, projekt testu K1). Kryterium główne nie odróżnia reguły U od zwykłego błędu.** Baza „losowo z k metod” jest zbyt słaba:
w K2 każda z 200 losowych podprzestrzeni trafia 3–4/6, ‖e‖² też 4/6, a heurystyka bez żadnej energii („taylor dla c≤0,25, potem tc”) trafia
5/6. W K1 (4 metody, bez tc_aff) werdykt `WSPARTE` przy ≥5/6 może paść także wtedy, gdy ‖e‖² i Haar trafiają tyle samo, bo przewaga jest
w PREREG tylko „opisowa”. P=0,0046 nie jest wtedy miarą czegokolwiek o U. Zalecenie: póki K1 jest ślepe, dopisać datowany ANEKS (bez edycji
PREREG.md), że tezę „U wybiera metodę lepiej niż zwykły błąd” wolno ogłosić tylko przy `advantage=true`, a samo ≥5/6 bez przewagi raportować
jako „zgodne, nieodróżnialne od kontroli”. Jeśli aneks nie powstanie przed predictions_g2 — to samo ograniczenie musi stać w WYNIK K1.

**U2 (istotna, opis). P=0,0087 w WYNIK.md stoi bez zastrzeżenia.** Liczba poprawna, ale przy powyższym (i przy zależnych dawkach: 0,05 i 0,1
dają identyczne rangi) nie jest wiarygodnym poziomem istotności. Dopisać wprost, że to baza formalna z PREREG, nieadekwatna; właściwym
odniesieniem są ‖e‖² i Haar.

**U3 (opis). „Reguła U przenosi się na rangę metod” — za mocno dla K2.** tc/taylor/ridge to te same rekordy co trop (potwierdzone liczbowo,
pkt 2), analityk widział rel_rms. Nowa informacja to wyłącznie położenie tc_aff, tc_aff_small i zero. Poprawne sformułowanie: „po dodaniu
trzech metod ranga U pozostaje zgodniejsza ze szkodą niż ‖e‖² (retrospektywnie)”. Przeniesienie rozstrzygnie dopiero K1.

**U4 (metoda). Top-1 bez marginesu przy niepewnej „prawdzie”.** Bootstrap blokowy (64 bloki, 4999): przy 0,25 taylor vs tc różnica rel_rms
−0,048, CI [−0,132; 0,039] — najlepsza metoda nierozstrzygnięta. Chybienia U przy 0,5 i 1,0 są natomiast realne (tc lepszy od tc_aff:
CI [−0,075; −0,009] i [−0,040; −0,012]). Przy resamplowaniu bloków U trafia 4/6 w 86% prób, ≥5/6 w 0,2%; U > ‖e‖² w 1% — wynik K2 „brak
przewagi w top-1” jest stabilny. W WYNIK brak CI jest odnotowany; warto wpisać te liczby.

**U5 (opisowo, nieprerejestrowane — tylko jako obserwacja).** Top-1 gubi wielkość błędu wyboru: żal (rel_rms wybranej − najlepszej) średnio
0,011 dla U wobec 0,192 dla ‖e‖² (przy 0,5: 0,043 vs 1,011). W obu chybieniach U stawia faktycznie najlepszą metodę na 2. miejscu. To
hipoteza do ewentualnego aneksu K1 (żal jako miara wtórna), nie wynik.

**U6 (drobne, procedura).**
- score.py zapisuje `vec_mse_ext` i `vec_mse_pred`, ale nie liczy flagi „rozbieżność >1%” z PREREG — dla K1 sprawdzić ręcznie lub skryptem.
- `waiter_u_rule.py` taguje `freeze/u_rule_pred/g2` bez sprawdzenia kodu wyjścia `git commit`; po K1 zweryfikować, że commit pod tagiem
  zawiera predictions_g2.json o sha z FROZEN_PRED.json.
- Tagi są lekkie (brak daty taggera) — kolejność opiera się na datach commitów i mtime plików; wystarczające wewnętrznie, nie dowód zewnętrzny.
- score_aff.json i WYNIK.md nie są jeszcze zacommitowane.
- K1 nie zawiera tc_aff, więc nie testuje trybu porażki z K2 (skip afiniczny zmniejsza błąd w U, a pogarsza odczyt); K1 jest prospektywną
  replikacją tropu na drugim modelu, nie testem tej dysocjacji.

## 4. Uczciwość opisu

Dobra. Nieślepość K2 jest zadeklarowana w PREREG, FROZEN_PRED.json i WYNIK.md; brak werdyktu głównego przed K1 jest napisany wprost;
`advantage=false` i zakaz ogłaszania „wyboru metody bez etykiet” są w tekście; korekta tropu (‖e‖² 0/6 dotyczyło porządku, w top-1 3/6)
jest rzetelna i potwierdzona. Zastrzeżenia: U2 i U3. Wynik K2 nie zmienia ustaleń o naprawialności (E041, tc_u H3) — to inne pytanie
(przewidywalność wyboru metody), zgodnie z rozróżnieniem w WYNIK.

## 5. Czy PREREG jest dobrym testem rozstrzygającym

Częściowo. Mocne strony: rozdział predict/score, sha i tag przed odczytem szkody, szkoda K1 z osobnego zamrożonego biegu, kontrole
‖e‖² i Haar zapisane razem z prognozą, kontrola vec_mse. Słabości: (a) próg sukcesu liczony względem bazy losowej, którą bije każda miara
energii i prosta heurystyka dawki (U1); (b) 6 dawek to faktycznie 2–3 reżimy; (c) jeden odczyt, jedna kohorta ślepa; (d) top-1 bez
marginesu (U4). K1 może obalić regułę (≤3/6) i może pokazać przewagę (`advantage=true`), ale samo `WSPARTE` bez przewagi niczego o U nie
rozstrzyga.

Pliki: `review_recompute.py`, `review_recompute.json` (ten katalog).

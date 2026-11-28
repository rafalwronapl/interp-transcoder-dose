# EXT-B-AFF — niezależna recenzja (Fable, 2026-11-20)

**Status: APPROVED_WITH_CORRECTIONS**

Werdykt z WYNIK.md (HA1 niespełniona → teza B rozszerzona na wariant afiniczny; HA2, HB1_aff, HB2_aff spełnione) jest
poprawny i odtwarza się z pełnego `result.json`. Poprawki dotyczą jednego zdania opisowego, jednej tolerancji i
uzupełnienia ograniczeń — nie zmieniają werdyktu.

## Co sprawdzono
- Przeczytane: PREREG.md, FROZEN.json, STAN.md, run_affine.py, `rel_rms`/`block_ci` w ext_B_20261119/extlib.py, WYNIK.md,
  log.txt, waiter.log, pilot.json, historia git.
- Własny skrypt `review_recompute.py` (wynik: `review_recompute.json`); nie importuje run_affine.py, extlib ani
  recompute_gates_20261120.py. Własna implementacja rel_rms i bootstrapu blokowego (losowanie 64 bloków ze zwracaniem,
  B=4999, percentyle 2,5/97,5), dwa ziarna (12345 i 2026).
- Dane: 256 rekordów, 64 bloki po 4 rekordy, 6 dawek, 7 predyktorów po 256 wartości, `zero` ≡ 0.
- Zamrożenie: sha256 PREREG.md, run_affine.py i ext_B run.py zgodne z FROZEN.json; brak różnic względem tagu
  `freeze/ext_B_aff/20261120`. Bieg wystartował 12:48 (po commicie zamrożenia 12:44:54), rc 0.
- Replikacja B0: `y` dla native/taylor/tc/ridge identyczne (max |różnica| = 0,0) z `result_gemma-3-270m.json` przy
  wszystkich dawkach; bloki TEST identyczne.

## Bramka FVU
medium_affine with_gain|W = 0,1522 ≤ 0,50 → PASS (with_gain|Wᵀ 0,739; no_gain 6,83/8,26). small_affine 0,1950 (Wᵀ 1,097).
Bez skipu 0,1721. Liczby w WYNIK.md zgodne. Wzór w kodzie (suma kwadratów błędu / suma kwadratów Y centrowanego
globalnie, wybór min FVU spośród 4 kombinacji) zgodny z PREREG.

## Moje liczby (rel_rms względem natywnego Δ)

| dawka | taylor | tc | tc_aff | tc_aff_small | ridge |
|---|---|---|---|---|---|
| 0,05 | 0,1401 | 1,3707 | 1,5459 | 1,7673 | 2,0902 |
| 0,1 | 0,2938 | 1,1832 | 1,4055 | 1,5695 | 2,0114 |
| 0,25 | 0,7850 | 0,8327 | 1,0840 | 1,0631 | 1,6787 |
| 0,5 | 1,3600 | 0,3494 | 0,3925 | 0,6623 | 0,9777 |
| 1,0 | 1,3493 | 0,0938 | 0,1188 | 0,1419 | 0,2365 |
| 2,0 | 1,1219 | 0,1293 | 0,1154 | 0,2106 | 0,2135 |

Identyczne z `analysis.rel_rms` w result.json i z tabelą w WYNIK.md (po zaokrągleniu).

| Hipoteza | Punkt | CI95 (ziarno 12345) | CI95 (ziarno 2026) | result.json | Kryterium | Wynik |
|---|---|---|---|---|---|---|
| HA1 tc_aff − zero @0,05 | +0,546 | [+0,378; +0,737] | [+0,381; +0,733] | [+0,374; +0,732] | hi < 0 | NIE |
| HA2 taylor − tc_aff @0,05 | −1,406 | [−1,576; −1,252] | [−1,578; −1,256] | [−1,575; −1,249] | hi < 0 | TAK |
| HB1_aff: tc_aff − taylor @1,0 | −1,231 | [−1,294; −1,154] | [−1,291; −1,156] | [−1,292; −1,155] | hi < 0 (i HA2) | TAK |
| HB2_aff: tc_aff − zero @1,0 | −0,881 | [−0,898; −0,861] | [−0,898; −0,861] | [−0,899; −0,861] | hi < 0 | TAK |
| HB2_aff: tc_aff − ridge @1,0 | −0,118 | [−0,152; −0,083] | [−0,153; −0,083] | [−0,152; −0,081] | hi < 0 | TAK |
| opis: tc_aff − tc @0,05 | +0,175 | [+0,094; +0,258] | [+0,096; +0,256] | [+0,092; +0,259] | — | afiniczny gorszy |
| opis: tc_aff − tc @1,0 | +0,025 | [+0,012; +0,040] | [+0,012; +0,039] | [+0,012; +0,040] | — | afiniczny gorszy |
| opis: tc_aff − tc @2,0 | −0,014 | [−0,019; −0,009] | [−0,019; −0,009] | (brak) | — | afiniczny LEPSZY |
| opis: tc_aff_small − zero @0,05 | +0,767 | [+0,537; +1,028] | [+0,535; +1,016] | (brak) | — | gorszy od zera |
| opis: tc − zero @0,05 | +0,371 | [+0,199; +0,562] | [+0,206; +0,566] | (brak) | — | gorszy od zera |
| opis: tc_aff − zero @0,25 | +0,084 | [−0,010; +0,183] | [−0,008; +0,181] | (brak) | — | nierozstrzygnięte |

HA1: 100% replik bootstrapu ma różnicę > 0; w 48 z 64 bloków tc_aff jest gorszy od zera; obie połowy bloków dają ten sam
znak (+0,49 / +0,60). Żadna bramka nie leży blisko progu — werdykty nie zależą od ziarna.

## Zgodność implementacji z PREREG
Zgodna: model T_aff (dekoder JumpReLU + b_dec + x@W_skip), wybór orientacji/konwencji na tekście, bramka 0,50, wariant bez
skipu w konwencji with_gain, kohorta TEST B0, ridge z zamrożonego fit_*.npz, bootstrap blokowy 4999, definicje HA1, HA2,
HB1_aff, HB2_aff i reguła werdyktu. Bez nulli HB3 — zgodnie z PREREG. Nie znalazłem błędu w kodzie analizy.

## Rozbieżności i uwagi
1. **Zdanie o dysocjacji jest za szerokie.** WYNIK.md: „wektorowo tc_aff jest lepszy od tc przy każdej dawce, a w odczycie
   gorszy”. W odczycie tc_aff jest gorszy przy 0,05–1,0, ale przy 2,0 jest lepszy (0,115 vs 0,129; CI [−0,019; −0,009]).
   Wiersz tabeli „afiniczny gorszy od bez skipu w odczycie” jest prawdziwy tylko dla podanych dawek 0,05 i 1,0.
2. **Tolerancja zgodności.** WYNIK.md podaje zgodność CI „do ~0,005”. Między trzema niezależnymi bootstrapami granice
   różnią się do ~0,008 (HA1 hi: 0,729 / 0,732 / 0,737). Bez znaczenia dla werdyktu; poprawić na „do ~0,01”.
3. **Pilot widział dane TEST przy dawce rozstrzygającej.** pilot.json (12:44, przed zamrożeniem 12:44:50 i w tym samym
   commicie) zawiera `y` dla 32 rekordów TEST przy 0,05; rel_rms tc_aff na tym pilocie = 2,04 da się z niego policzyć.
   Pilot nie uruchamia analizy i drukuje tylko bramkę i ETA, a PREREG (12:36) i kod (12:41) powstały wcześniej, więc nie
   widzę śladu dopasowania hipotez do wyniku — ale to powinno być zapisane wprost w Ograniczeniach (obecne „wybór był po
   pilocie” tego nie mówi).
4. **Brak recenzji przed startem** — odnotowany w FROZEN.json i STAN.md; WYNIK.md powinien to powtórzyć w Ograniczeniach.
5. **Skala efektu przy 0,05.** RMS natywnego Δ odczytu przy 0,05 to 0,048 logita (przy 1,0: 3,73). „Gorszy od zera”
   oznacza błąd bezwzględny ok. 0,074 logita. tc_aff nie odwraca znaku: korelacja z natywnym +0,30, nachylenie +0,29,
   ale amplituda predykcji 1,41× natywnej (tc: korelacja 0,31, amplituda 1,27×; taylor: 0,99 / 0,98×). Przy 1,0 tc_aff ma
   korelację 0,995 i nachylenie 0,99. Warto dopisać, żeby „odwrócenie” czytać jako odwrócenie rankingu metod wzdłuż dawki,
   nie jako odwrócenie znaku odczytu, i żeby było jasne, że mowa o bardzo małym efekcie bezwzględnym.
6. „Gorszy od zera” (CI lo > 0) jest stwierdzeniem mocniejszym niż zarejestrowane kryterium HA1 (hi < 0 niespełnione).
   Dane je popierają, ale to obserwacja opisowa, nie bramka z PREREG — oznaczyć tak w tabeli.
7. „Oba L0” w Interpretacji: small_affine był w PREREG tylko opisowy; CI [+0,54; +1,03] policzyłem dopiero w recenzji —
   można je dopisać z oznaczeniem „opisowo”.

## Czy interpretacja przesadza
W zasadzie nie. Twierdzenie „odwrócenie nie jest artefaktem braku skipu” jest uzasadnione w zakresie jednej komórki
(gemma-3-270m L15 16k, jeden odczyt she−he, 64 bloki, oficjalne wagi Gemma Scope 2). „I to silniej” jest poparte dla
medium_affine przy 0,05 (CI [+0,09; +0,26]) — opisowo. Punkt przejścia tc_aff względem zera leży między 0,25
(nierozstrzygnięte) a 0,5 (0,39), czyli później niż dla tc bez skipu (0,83 już przy 0,25) — zgodne z tezą, warto podać.
Nie uogólniać na inne modele, warstwy, szerokości ani inne transkodery ze skipem.

## Poprawki do WYNIK.md (dla autora; recenzent nie edytował innych plików)
- Zdanie o dysocjacji: „…przy każdej dawce, a w odczycie gorszy przy 0,05–1,0 (przy 2,0 nieznacznie lepszy: 0,115 vs 0,129)”.
- „zgodne do ~0,005” → „do ~0,01”.
- Ograniczenia: dopisać pilot z danymi TEST (32 rekordy, dawka 0,05) przed zamrożeniem oraz brak recenzji przed startem.
- Dopisać skalę: RMS natywnego Δ przy 0,05 = 0,048 logita; tc_aff nie odwraca znaku (korelacja +0,30), zawyża amplitudę.
- Oznaczyć „gorszy od zera (CI lo > 0)” i small_affine jako opisowe.

## Pliki recenzji
- `analysis/ext_B_affine_20261120/review_recompute.py` — skrypt przeliczenia.
- `analysis/ext_B_affine_20261120/review_recompute.json` — pełne liczby.

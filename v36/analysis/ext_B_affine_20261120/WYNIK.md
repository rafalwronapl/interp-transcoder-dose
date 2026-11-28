# EXT-B-AFF — WYNIK (2026-11-20)

Werdykt HA1: **NOT_SUPPORTED** — afiniczny skip NIE usuwa odwrócenia przy małej dawce; wg PREREG teza B **rozszerzona** na wariant afiniczny. HA2, HB1_aff, HB2_aff: SUPPORTED.

Liczby przeliczone niezależnym skryptem `analysis/fable_leads_20261120/recompute_gates_20261120.py` z pełnego `result.json`
(własny bootstrap blokowy seed 777, B=4999); zgodne z `analysis` w result.json do ~0,01 na granicach CI (recenzja Fable: ±0,008 między ziarnami).

Bramka FVU (zwykły tekst): medium_affine with_gain|W 0,152 ≤ 0,50 PASS (small_affine 0,195; bez skipu 0,172; Wᵀ 0,74/1,10 — orientacja z #760 błędna). TEST 256 rekordów / 64 bloki.

rel_rms odczytu (she−he) względem natywnego Δ:

| dawka | taylor | tc (bez skipu) | tc_aff | tc_aff_small | ridge | zero |
|---|---|---|---|---|---|---|
| 0,05 | 0,140 | 1,371 | 1,546 | 1,767 | 2,090 | 1,000 |
| 0,25 | 0,785 | 0,833 | 1,084 | 1,063 | 1,679 | 1,000 |
| 1,0 | 1,349 | 0,094 | 0,119 | 0,142 | 0,237 | 1,000 |
| 2,0 | 1,122 | 0,129 | 0,115 | 0,211 | 0,213 | 1,000 |

| Hipoteza | Różnica (CI95 blokowe) | Kryterium | Wynik |
|---|---|---|---|
| HA1 tc_aff − zero @0,05 | [+0,380; +0,729] | hi < 0 | NIE (tc_aff gorszy od zera) |
| HA2 taylor − tc_aff @0,05 | [−1,571; −1,253] | hi < 0 | TAK |
| HB1_aff: HA2 i tc_aff − taylor @1,0 | [−1,291; −1,157] | hi < 0 | TAK |
| HB2_aff: tc_aff − zero @1,0 / tc_aff − ridge @1,0 | [−0,899; −0,861] / [−0,155; −0,083] | oba hi < 0 | TAK |
| opisowo tc_aff − tc @0,05 / @1,0 | [+0,091; +0,256] / [+0,012; +0,040] | — | afiniczny gorszy od bez skipu w odczycie |

Uwaga: wektorowo (vec_mse) tc_aff jest lepszy od tc przy każdej dawce (np. 0,05: 6864 vs 10722; 1,0: 6,1e5 vs 8,0e5), a w odczycie gorszy przy 0,05–1,0 (przy 2,0 lepszy: 0,115 vs 0,129) — dysocjacja błąd wektora vs błąd odczytu w zakresie 0,05–1,0. Skala: RMS natywnego Δ odczytu przy 0,05 = 0,048 logita; tc_aff nie odwraca znaku (korelacja z natywnym +0,30), tylko zawyża amplitudę ~1,41×; „odwrócenie” = zmiana rankingu metod wzdłuż dawki. Punkt przejścia tc_aff vs zero między 0,25 a 0,5. „Gorszy od zera” (CI lo>0) i small_affine (CI [+0,54; +1,03]) — opisowo, nie bramki PREREG.

## Interpretacja
Odwrócenie dawki (TC gorszy od zera przy 0,05, a najlepszy przy 1,0 obok ridge) nie jest artefaktem braku skipu: występuje, i to silniej, w oficjalnym transkoderze afinicznym Gemma Scope 2 (oba L0). Prognoza z PREREG (HA1 tak 55%) chybiona.

## Co to zmienia w tezie B
Rozszerzenie zakresu: „gorszy od zera przy małej dawce” obejmuje też wariant z afinicznym skipem (medium i small) w B0. Szczegóły: `papers/B_v19_20261120/ZMIANY_PO_TESTACH.md`. E041: bez wpływu.

## Ograniczenia
Jedna komórka (gemma-3-270m L15), jeden odczyt, 64 bloki; konwencja wejścia/orientacja W_skip wybrana na tekście (nie na TEST), ale wybór był po pilocie; brak nulli HB3; small_affine tylko opisowo; rel_rms zero ≡ 1 z definicji; pilot.json sprzed zamrożenia zawiera y dla 32 rekordów TEST przy 0,05 (PREREG i kod wcześniej, pilot bez analizy — brak śladu dopasowania); brak recenzji przed startem.

Recenzja: `RECENZJA.md` — Fable, przeliczenie niezależne: APPROVED_WITH_CORRECTIONS (poprawki redakcyjne wprowadzone 20.11, werdykt bez zmian).

# ANEKS_FVU_TEKST — bramka jakości transkodera na zwykłym tekście (decyzja C 20.11.2026 ~05:10)

**Zmiana (tylko bramka FVU):** FVU transkodera liczone na ZWYKŁYM TEKŚCIE — wszystkie tokeny bez BOS, te same 4 teksty co `fvu_check/fvu_gemma2_variants.py` (stała `GATE_TXT` w run.py), x = wyjście pre-FFN RMSNorm, y = wyjście post-FFN norm warstwy L, FVU centrowane globalnie. Próg ≤ 0,65 (jak ANEKS_FVU). Dotyczy obu modeli (gemma-2-2b L22; gemma-3-270m L15). Konwencja wejścia nadal = wariant o mniejszym FVU, teraz liczonym na zwykłym tekście. FVU na ostatnim tokenie rekordów FIT B (centrowane i niecentrowane) zapisywane wyłącznie opisowo (`B_last_token_descr` w wyniku/pilocie).

**Uzasadnienie:** centrowana FVU na 64 ostatnich tokenach dwóch szablonów różniących się tylko imieniem ma znikomy mianownik (wariancja między próbkami ≈ 0,41 normy) — artefakt metryki, nie konwencji. Diagnoza `fvu_check/fvu_gemma2_variants.json` (gemma-2-2b): zwykły tekst no_gain 0,390 / with_gain 0,425; B ost. token centrowane 0,79 / niecentrowane 0,13; per szablon 2,4. Gemma-3-270m na danych B: 0,57 (B0 już zakończony wg ANEKS_FVU — wynik bez zmian, nowa bramka obowiązuje przy ewentualnym ponowieniu).

**Konwencja gemma-2-2b:** README Gemma Scope: wejście tuż po pre-MLP RMSNorm z gain sfałdowanym w W_in → wariant `no_gain` (z·gain⁻¹). Reguła min-FVU na zwykłym tekście wybiera `no_gain` (0,390 < 0,425) — zgodnie z README.

**Bez zmian:** hipotezy HB1–HB3, wszystkie inne progi, nulle, dawki, bramka pilota (equiv, ETA ≤ 3 h), dane B, analiza. Selftest PASS (nowe testy `fvu_gate_text`, `fvu_gate_stop` na makiecie warstwy).

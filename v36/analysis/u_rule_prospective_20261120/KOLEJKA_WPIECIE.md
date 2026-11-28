# U-RULE K1 — wpięcie do kolejki (25.11)

Obowiązuje kolejność czułość T-e → ponowienie E3 (Yi bez mmap) → U-RULE K1 → arytmetyka OLMo. Kontrakt K1 wiąże 64 zamrożone bloki TEST EXT-B i 32 bloki FIT oraz limit 105 operacji. Planowany czas 21,6 min jest oszacowaniem z pomiarów składowych EXT-B. Po niezależnej akceptacji `tools/queue_restart.py u_rule` uruchamia czekacz, który weryfikuje `pre_run_k1_snapshot.json` i `pre_run_k1_review.json`. Gdy E3 zakończy się i zwolni się co najmniej 6 GiB RAM, czekacz wywołuje `research_checks launch`. Przed oceną prognoza musi zgadzać się z zapisem zamrożenia i tagiem Git. Poniżej zachowano opis przed wpięciem.

Stan: K1 nie da się policzyć bez forwardów — `predict.py --cohort g2` (zamrożony, FROZEN.json) liczy energie błędu w U z natywnych delt
gemma-2-2b L22 (strumieniowo, ~6 GiB). Szkoda odczytu już jest (`ext_chain_20261119/B_gemma2_DONE` 22.11 12:43, `ext_B_20261119/result_gemma-2-2b.json`).
Czekacz `tools/waiter_u_rule.py` jest gotowy: ma waiter_guard (23.11), krok `u_rule` jest w queue_chain jako LIGHT (DONE/FAIL/ALIVE zdefiniowane),
po predict od razu sha + commit + tag `freeze/u_rule_pred/g2/20261120`, potem (B_gemma2_DONE już jest) `score.py --cohort g2` -> U_RULE_DONE/FAIL.
Poprzedni czekacz umarł 20.11 19:34 (log urwany, brak FAIL — sprzed waiter_guard).

**Ślepość (zapisać w WYNIK):** wynik b_g2 jest znany wykonawcom od 22.11; ślepość prognozy opiera się wyłącznie na zamrożonym `predict.py`
(sha w FROZEN.json; nie czyta wyniku ext_B). Czekacz zapisuje `b_g2_result_existed_at_freeze=true` w FROZEN_PRED.json.

**Wpięcie (decyzja C/właściciela kolejki):** krok LIGHT, nie potrzebuje miejsca w ORDER; czeka na Q.check('u_rule', 6) 2× i brak ciężkiego biegu.
Start: `pythonw.exe tools/waiter_u_rule.py` (z katalogu labu, Q.PY). Przed startem: sha `predict.py`/`score.py` zgodne z FROZEN.json.
Koszt: jeden forward-pass strumieniowy gemma-2-2b (dziesiątki minut), potem score bez modelu.

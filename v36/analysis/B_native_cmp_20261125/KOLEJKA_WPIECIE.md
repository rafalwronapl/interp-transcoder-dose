# Jak wpiąć krok `bnatcmp` (B-NATCMP: IG/HVP vs TC + koszt) — NIE wpięte (25.11: biegnie B-WIDE2, koniec ~26.11 5:00)

Ten plik nie zmienia kolejki. Czekacz: `tools/waiter_bnatcmp.py` (obudowa `waiter_guard`, stała ścieżka Pythona). Bez wpisów poniżej
kończy się od razu `BNATCMP_FAIL` („queue_chain bez wpisu bnatcmp”) — celowo.

Wpisy w `tools/queue_chain.py` (analogicznie do `bwide2x`, linie ~387–390):
```python
DONE['bnatcmp'] = [A / 'B_native_cmp_20261125/BNATCMP_DONE', A / 'B_native_cmp_20261125/BNATCMP_FAIL']; ALIVE['bnatcmp'] = ('tools/waiter_bnatcmp.py', 'B_native_cmp_20261125/cmp.py')
HEAVY = tuple(HEAVY) + ('analysis/B_native_cmp_20261125/cmp.py',); STOP_FILES['bnatcmp'] = [A / 'B_native_cmp_20261125/STOP_BNATCMP']; GIB['bnatcmp'] = 7.0
ORDER.insert(ORDER.index('bwide2x') + 1, 'bnatcmp'); PREV['bnatcmp'] = 'bwide2x'; PREV['e3b'] = 'bnatcmp'; WAITER['bnatcmp'] = 'tools/waiter_bnatcmp.py'   # następnik bwide2x = e3b (stan 25.11)
```
(miejsce wg decyzji C; B ma pierwszeństwo — naturalnie zaraz po `bwide2x`). Potem `check_graph` + DRY kolejki i restart zależnego czekacza.

Start czekacza (po wpięciu i po FROZEN.json): `C:\Users\rafal\miniconda3\python.exe C:\Users\rafal\interpretability-lab\tools\waiter_bnatcmp.py`
(sprawdzenie bez skutków: `DRY=1`).
Przebieg: FROZEN.json → 3× `Q.ready_key('bnatcmp')` co 60 s → `pilot_gate` tryb B (`--limit-h 3`, 36 jednostek, pilot 6) → `cmp.py --run` → `result.json`.
Szacunek 1,5–2 h, RAM ≥ 7 GiB (gemma-2-2b). Wznowienie: przemianować `BNATCMP_FAIL` i `pilot/PILOT_OVER`, uruchomić czekacz ponownie (jednostki wznawialne).
Po DONE: `python analysis/B_native_cmp_20261125/cmp.py --analyze`.

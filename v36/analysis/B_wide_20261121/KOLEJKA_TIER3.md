# Jak wpiąć krok `bwide3` (B-WIDE Tier 3) do kolejki — dla osoby naprawiającej `tools/queue_chain.py`

Ten plik NIE zmienia kolejki (decyzja: `queue_chain.py` edytuje tylko agent naprawiający kolejkę). Czekacz gotowy: `tools/waiter_bwide3.py`
(zamrożony w `FROZEN_T3.json`). Bez wpisów poniżej czekacz kończy się od razu `BWIDE3_FAIL` („queue_chain bez wpisu bwide3”) — celowo.

Wpisy w `tools/queue_chain.py` (analogicznie do `bwide1`):
1. `ORDER`: dodać `'bwide3'` w miejscu wskazanym przez C (propozycja: po `olmo`/`tc` — OLMo ma pierwszeństwo; ~4,5–5,5 h, limit 8 h).
2. `PREV['bwide3'] = '<poprzedni krok>'` (i ewentualnie `PREV[<następny>] = 'bwide3'`).
3. `GIB['bwide3'] = 6.0` (TC Llama fp32 ≈ 2,2 GB + strumień modelu).
4. `DONE['bwide3'] = [A / 'B_wide_20261121/BWIDE3_DONE', A / 'B_wide_20261121/BWIDE3_FAIL']`.
5. Mapa czekaczy/procesów (jak linia `'bwide1': ('tools/waiter_bwide.py --tier 1', 'b_wide_20261121/run.py --run --tier 1')`):
   `'bwide3': ('tools/waiter_bwide3.py', 'b_wide_20261121/tier3.py')`.
6. `WAITER['bwide3']` (asercja `check_graph`) i `STOP_FILES['bwide3'] = ['B_wide_20261121/STOP_BWIDE3']`, jeśli kolejka ma te mapy (rec. Fable M2);
   jeśli kolejka ma `Q.check`/`waiter_guard`/`Q.PY` — czekacz można na nie przepiąć przy wpinaniu (dziś używa `Q.ready_key`).
7. Jeśli bez skoku RAM: dodać do `NO_SKIP`. Uzupełnić asercje selftestu kolejki (lista ORDER/PREV), jeśli je ma.

Start czekacza (pełna ścieżka Pythona, jak przy innych krokach):
`C:\Users\rafal\miniconda3\python.exe C:\Users\rafal\interpretability-lab\tools\waiter_bwide3.py`
(sprawdzenie bez skutków: `DRY=1` → wypisuje GIB/ORDER/gotowość, nie pisze DONE/FAIL).

Przebieg czekacza: czeka na `FROZEN_T3.json` → 3× `Q.ready_key('bwide3')` co 60 s → faza 1 `tier3.py --select` (selekcja warstw na FIT,
pobranie TC wybranych warstw, `SELEKCJA_T3.json`, jednostki nietestowalne) → faza 2 `tools/pilot_gate.py` tryb B (`--limit-h 8
--units-total 48 --pilot-units 6 --probe glob:analysis/B_wide_20261121/units_T3/*.json`, katalog `pilot_T3/`) → `tier3.py --run`.
Każdy błąd (wyjątek, rc≠0 selekcji, PILOT_OVER, STOP) → `BWIDE3_FAIL` przez `tools/finish.py`; `BWIDE3_DONE` tylko rc=0 i `result_T3.json`.
STOP ręczny: plik `analysis/B_wide_20261121/STOP_BWIDE3`. Wznowienie: usunąć/przemianować `BWIDE3_FAIL` i `pilot_T3/PILOT_OVER`, potem ponowny start czekacza (selekcja i jednostki są wznawialne).
Po DONE: `python analysis/B_wide_20261121/tier3.py --analyze` → `result_T123.json` (werdykt łączny, ANEKS_TIER3 §5).

Czekacz `tools/waiter_bwide3.py` NIE jest w plikach zamrożonych (FROZEN_T3.json): może być przepięty na `Q.check`/`waiter_guard`/`Q.PY` przy wpinaniu; zamrożone są tier3.py, aneks i selekcja.

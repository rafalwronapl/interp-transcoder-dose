# Jak wpiąć krok `bwide2x` (B-WIDE2 + naprawa Llamy) — NIE wpięte (25.11: priorytet ma E3)

Ten plik nie zmienia kolejki. Czekacz: `tools/waiter_bwide2x.py` (obudowa `waiter_guard`: rejestr żywych kroków, FAIL przy każdym wyjściu).
Bez wpisów poniżej czekacz kończy się od razu `BWIDE2X_FAIL` („queue_chain bez wpisu bwide2x”) — celowo.

Wpisy w `tools/queue_chain.py` (analogicznie do `bwide3`):
1. `ORDER`: dodać `'bwide2x'` **po E3** (i po krokach, które C wskaże); realnie ~19–21 h, limit 22 h (pilot ×1,5 = 33 h).
2. `PREV['bwide2x'] = '<poprzedni krok>'` (ewentualnie `PREV[<następny>] = 'bwide2x'`).
3. `GIB['bwide2x'] = 6.0` (TC Llamy fp32 ≈ 2,2 GB + strumień modelu).
4. `DONE['bwide2x'] = [A / 'B_wide2_20261125/BWIDE2X_DONE', A / 'B_wide2_20261125/BWIDE2X_FAIL']`.
5. Mapa czekaczy/procesów: `'bwide2x': ('tools/waiter_bwide2x.py', 'B_wide2_20261125/bwide2.py')`.
6. `HEAVY`/`NO_SKIP`: krok ciężki (nie w NO_SKIP). `WAITER['bwide2x']`, `STOP_FILES['bwide2x'] = ['B_wide2_20261125/STOP_BWIDE2X']`, jeśli kolejka ma te mapy; asercje selftestu kolejki.

Start czekacza (po wpięciu): `C:\Users\rafal\miniconda3\python.exe C:\Users\rafal\interpretability-lab\tools\waiter_bwide2x.py`
(sprawdzenie bez skutków: `DRY=1`).

Przebieg: czeka na `FROZEN.json` → 3× `Q.ready_key('bwide2x')` co 60 s → faza 0 `bwide2.py --adapter-test` (Llama Site3R, 8 rek. FIT;
`adapter_test.json` ok=False → FAIL) → faza 1 `--select` (selekcja FIT, `SELEKCJA.json`, `PLAN.json`, pobranie TC ≤ 9 GB, jednostki
nietestowalne) → faza 2 `tools/pilot_gate.py` tryb B (`--limit-h 22`, sonda `units*/*.json`, `pilot/`) → `--run` → `result.json`.
Wznowienie: usunąć/przemianować `BWIDE2X_FAIL` i `pilot/PILOT_OVER`, ponownie uruchomić czekacz (selekcja i jednostki są wznawialne).
STOP ręczny: `analysis/B_wide2_20261125/STOP_BWIDE2X`. Po DONE: `python analysis/B_wide2_20261125/bwide2.py --analyze`.
Adapter-test nie był uruchomiony przed zamrożeniem (25.11 wolne 4 GiB RAM przy biegu E3) — dlatego jest twardą fazą 0 czekacza.

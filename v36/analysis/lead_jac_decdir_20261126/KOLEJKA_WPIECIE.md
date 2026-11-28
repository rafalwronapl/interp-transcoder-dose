# Jak wpiąć B-JAC-DECDIR do kolejki (NIE edytowano tools/queue_chain.py — robi to koordynator)
Krok: `decdir`. Czekacz: `tools/waiter_decdir.py` (do wpięcia loguje „nie wpięty”, nic nie uruchamia). Lekki: gemma-3-270m, < 3 GiB RAM, szac. < 30 min (limit pilota 1 h).
**Instrukcja: wpiąć NA POCZĄTEK kolejki** (krok < 1 h; brak zależności danych od innych kroków; czyta tylko zamrożone lead_jac_001 i result_001.json).
Dopisać w `tools/queue_chain.py` (wzór: wpisy `h7c`):
```python
ORDER: 'decdir' jako pierwszy oczekujący krok
PREV['decdir'] = None (lub krok właśnie biegnący)   # i PREV dotychczasowego pierwszego oczekującego = 'decdir'
GIB['decdir'] = 3.0
DONE['decdir'] = [A / 'lead_jac_decdir_20261126/DECDIR_DONE', A / 'lead_jac_decdir_20261126/DECDIR_FAIL']
ALIVE['decdir'] = ('tools/waiter_decdir.py', 'lead_jac_decdir_20261126/run.py')
HEAVY: dodać 'analysis/lead_jac_decdir_20261126/run.py'
STOP_FILES['decdir'] = ['lead_jac_decdir_20261126/STOP_DECDIR']
WAITER['decdir'] = 'tools/waiter_decdir.py'
NO_SKIP: dodać 'decdir'
```
Start czekacza (DOPIERO po wpięciu i zamrożeniu — guard wybierany przy starcie; tło, BelowNormal): `C:\Users\rafal\miniconda3\pythonw.exe tools\waiter_decdir.py`.
Sprawdzenie: `DRY=1 python tools/waiter_decdir.py` → `decdir (True, ...) frozen True`; `python -c "import sys;sys.path.insert(0,'tools');import queue_chain as Q;Q.check_graph()"`.
Bieg: pilot_gate tryb B, 32 jednostki, sonda `regex:stdout_decdir.txt::decdir unit [0-9]+/32 `, limit 1,0 h (×1,5). Koniec: DECDIR_DONE (rc=0 i out/RESULT.md) albo DECDIR_FAIL.
Po biegu: WYNIK.md + recenzja post (świeży agent), wpis do Dorobek_programu_badawczego_2026-10-22.md.

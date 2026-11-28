# Re-recenzja adwersarialna EXT-B (R2) — Opus, 19.11.2026

**Werdykt: APPROVED** (po drobnych poprawkach wprowadzonych w tej recenzji w run.py i PREREG.md; extlib.py bez zmian). Modeli nie uruchamiałem; `python run.py --selftest` PASS (13/13).

## Naprawy z R1 — sprawdzone
- HB3: iso jako wymóg minimalny, ODPORNA = także cov (aktywacje) i perm; perm w grupach szablon×kierunek; cov_delta opisowo — poprawnie (run.py analyze).
- Haki w deepcopy czyszczone; assert |1+w|>1e-3; STOP przy FVU>0,5; prognoza konwencji w PREREG — OK. (Brak STOP przy różnicy konwencji <10% — akceptowalne, FVU zapisane.)
- N4, p-rangi, bootstrap, null dla ridge — wdrożone.

## readout_grad — kluczowe pytania
- **Kolejność haków:** pre-hooki modułu wykonują się w kolejności rejestracji; Stream._mk_load rejestrowany w __init__, `nograd` później → wyłączenie gradientu działa PO załadowaniu wag. Zresztą requires_grad wag nie wpływa na poprawność dlt.grad (tylko koszt).
- **Przeżycie grafu po `to('meta')`:** w torch 2.11 `_has_compatible_shallow_copy_type(cpu, meta)=False`, więc `Module._apply` podstawia NOWY Parameter zamiast `set_data`; graf trzyma stare tensory CPU. Sprawdzone empirycznie na zabawkowym module z hakami load/nograd/free (gradient = analityczny, waga po fakcie na meta). Ryzyko zależne od wersji torch — pilot (różnica skończona, próg 5%) i tak to wyłapie (crash albo geq>0,05 → bramka).
- Wiersze batcha są niezależne, więc `sum().backward()` daje g per wiersz — OK.
- **Poprawione:** g liczony był w punkcie czystym, a R1 żądał punktu natywnie spatchowanego → dodany `at=pr['native']`.

## Inne
- **Poprawione (istotne):** N2 cov „z aktywacji” brał tylko 128 wierszy ostatniego tokenu → rząd ≤127, czyli zarzut A2 nienaprawiony w istocie. Dodany shrinkage Ledoit-Wolf (pełny rząd, test w selftest).
- n4_draws, cos2, prank: poprawne (selftest: zachowana składowa wzdłuż g i norma; prank = (1+#)/(K+1)).
- Bootstrap: wiersze sparowane po rekordach, bloki = pary imion (4 rekordy) — OK; B podniesione 1999→4999.
- Selftest pokrywał tylko gałąź pozytywną i nie dotykał p-rang/cos² — dodane syntetyki 3 gałęzi werdyktu i ścieżki null_row_mse.
- Progress: total 20 = 4×1 + 2×8, wznowienie liczy zrobione dawki — OK (ETA po wznowieniu zaniżone przez reset t0; kosmetyka).
- Bramka: equiv_ok (≤2e-3 i geq<0,05) i eta_h≤3; ETA uwzględnia 7K wariantów + gradient. OK. Wznowienie zmienia losowania nulli — odnotowane w PREREG.

## Rozstrzygnięcie w STAN.md
Trafne. Zgodne z PRACE_POKREWNE_WERYFIKACJA §3: mail 77 dotyczy przywileju bazy/koncentracji współrzędnych; B porównuje wpływ wektorów o równej normie. Rzeczywista słabość B (1 izotropowe losowanie, kontrast z SAE osłabiony przez Lee–Heimersheima) jest w main.tex l. 47/106/166 ujawniona, a test ją adresuje. Uwaga: §3 słusznie zauważa, że wynik wobec iso jest prawdopodobnie zachowawczy — warto to dopisać do interpretacji wyników cov.

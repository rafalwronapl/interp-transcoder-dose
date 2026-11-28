# RECENZJA_PRE — B-NULL-K512 (niezależna, przed startem; Fable, 20.11.2026)

Zakres: PREREG.md, run.py, pilot.json, FROZEN.json, tag freeze/b_null_k512/20261120 (commit c0d02fba), zamrożony kod B0
(analysis/ext_B_20261119/run.py, extlib.py), result/fit B0, tools/waiter_b_null.py, docs/audyty_2026-11-20/B_NULL_ODPORNOSC.md, mail 77.
Wyników testu nie ma (brak result.json) — recenzja sprzed pomiaru.

## WERDYKT: APPROVED (z warunkami raportowania W1–W4, zapisanymi tu PRZED biegiem; kod i prereg bez zmian)

## Co sprawdzono
1. Zamrożenie. Tag wskazuje c0d02fba; względem tagu różni się wyłącznie pole `commit` w FROZEN.json (null → sha, nieuniknione). PREREG/run.py/pilot
   identyczne z tagiem; katalog ext_B czysty w git i identyczny w c0d02fba i HEAD. Selftest run.py: PASS (normy 4 nulli, determinizm wznowienia).
2. Zgodność z B0. Ta sama kohorta (name_blocks()[1], 64 bloki × 4 = 256), ta sama dawka 1,0, ten sam podział grup perm (szablon|kierunek, po 64
   rekordy, po jednym na blok), gradient n4 w tym samym punkcie (at=natywny Δ), cov = covL_act_1.0 (kowariancja aktywacji MLP z FIT, jak „cov” w B0),
   te same funkcje null_draws/n4_draws/prank/ys importowane, nie kopiowane. Pilot: parytet y_native, y_tc z zapieczętowanym B0 = 0,0 (bramka 2e-3
   jest też w --run). tc_mse B0 = 0,12229.
3. Null perm. Derangement w obrębie grupy szablon×kierunek, wiersz przeskalowany do ||e_i||; test Monte Carlo hipotezy „przypisanie błędu TC do
   rekordu jest wymienne w grupie” — poprawny, p=(1+#{null≤TC})/(K+1) ma poziom ≤ α. Pary F2M/M2F tego samego bloku mają e' = −e, ale leżą
   w różnych grupach, więc null ich nie miesza; zależność w bloku obsługuje bootstrap blokowy.
4. Null n4. Składowa wzdłuż g_i zachowana, reszta zastąpiona losowym kierunkiem ⟂ g_i o tej samej normie → w 1. rzędzie odczyt identyczny z TC;
   test dotyczy więc wyłącznie efektów wyższego rzędu części ortogonalnej. Definicja zgodna z opisem HN2.
5. Rozdzielczość. p_min = 1/513 = 0,00195 (perm, n4), 1/129 = 0,00775 (cov, iso) — oba < 0,01. Próg: perm/n4 przechodzą przy ≤4 losowaniach
   nullu ≤ TC; cov/iso tylko przy 0 (zero tolerancji).
6. Oczekiwana moc z 32 losowań B0 (z = (TC − średnia)/SD): iso −9,9; cov −11,6; perm −3,8 (oczekiwane ~0,04 trafień na 512);
   n4 −2,4 (oczekiwane ~4 trafienia na 512 — dokładnie na progu).
7. Wyciek. Brak: żadnych etykiet ani dopasowania na TEST; conv i covL z FIT (bloki rozłączne); perm z konieczności używa błędów TEST (to jest null).
   Kohorta już widziana — jawnie ujawnione w etykiecie („test odporności, nie nowe dane”).
8. Czy rozstrzyga zarzut 77. Tak w części, która B dotyczy: zarzut (a) „null izotropowy ignoruje anizotropię” rozstrzygają HN3 (cov) i HN1 (perm);
   zarzut (b) o bazie nie dotyczy B. HN2 wykracza poza zarzut 77 (pomocnicza).

## Uwagi (nieblokujące) i warunki
- W1 (luka preregu): brak reguły decyzji dla HN2. Ustalam przed biegiem: HN2 nie → w B napisać „względem n4 nieodróżnialny przy α=0,01; przewaga
  jest zgodna ze składową błędu wzdłuż gradientu odczytu”; HN2 tak → podać p z K=512. Nie wolno dopisywać innej reguły po wyniku.
- W2 (HN2 na ostrzu): przy oczekiwanych ~4 trafieniach wynik HN2 będzie w dużej mierze szumem Monte Carlo (SE p ≈ 0,004). Raportować liczbę trafień
  i 95% przedział Cloppera–Pearsona dla p każdego nullu; jeśli dla n4 przedział zawiera 0,01 — opisać HN2 jako „na granicy rozdzielczości K=512”,
  bez mocnego zdania w żadną stronę. Ewentualne zwiększenie K dla n4 = osobny aneks z własnym ziarnem, nie doklejanie do tego biegu.
- W3 (zakres wniosku): p-ranga jest warunkowa na tej kohorcie (zmienność losowań, nie rekordów). Uogólnienie tylko przez bootstrap blokowy; jeśli
  jego CI dla perm zawiera 0 mimo HN1 = tak, zdanie ograniczyć do „na tej kohorcie”. Zawsze podać stosunek do mediany (B0: 0,74 perm).
- W4 (ziarno): default_rng([20261120,0,0]) daje ten sam strumień bitów co default_rng(20261120) = generator nulli B0 (SEED+1) — numpy dopełnia
  entropię zerami (sprawdzone). Dotyczy tylko pierwszego kawałka perm (32 losowania); B0 zużywał ten strumień na normalne iso, tu idzie na permutacje,
  więc losowania NIE powtarzają perm z B0 i statystyka nie jest skażona. W raporcie nie pisać „całkowicie nowe ziarno” bez tego zastrzeżenia.
- Porządkowe: (i) docstring waiter_b_null.py mówi o bramce ETA ≤ 1 h i pilocie „w środku” — run.py --run nie ma bramki ETA (prereg: ≤1,5 h, pilot
  0,82 h zrobiony osobno); bez wpływu na wynik. (ii) sha run.py w ext_B/FROZEN.json jest sprzed ANEKS_ETA (zmiana progu ETA 20.11 10:49, po wyniku B0
  z 02:58) — pochodzenie funkcji nulli zabezpiecza commit c0d02fba i parytet 0,0, nie tamto sha. (iii) cov_delta z B0 pominięty — to null
  najłatwiejszy dla TC (mediana 3,2), więc pominięcie nie sprzyja tezie. (iv) HN3 jako koniunkcja, 3 testy bez korekty przy α=0,01 — ujawnione, OK.

## Podsumowanie
Projekt poprawny i zgodny z B0; HN1 i HN3 rozstrzygają zarzut 77 z wystarczającą rozdzielczością. Słabym punktem jest HN2 (brak reguły decyzji,
moc na granicy) — naprawione warunkami W1–W2 bez ruszania zamrożonych plików. Start dozwolony.

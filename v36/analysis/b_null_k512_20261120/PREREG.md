# B-NULL-K512 — prerejestracja (20.11.2026), etykieta: TEST odporności nullu (nie nowe dane)
Cel: sprawdzić, czy teza B „błąd TC jest korzystnie zorientowany” nie jest artefaktem słabego nullu (zarzut z maila 77 wobec arXiv:2610.06903:
izotropowy kierunek tej samej normy ignoruje anizotropię; przy K=32 p-ranga ma podłogę 1/33 ≈ 0,03).
Zakres: kohorta B0 (64 bloki, 256 rekordów, gemma-3-270m L15, TC bez skipu, ext_B_20261119), dawka 1,0, operator pełny. Te same rekordy
co B0 (już widziane) — nowe są tylko losowania nulli (ziarno 20261120). Zamrożony kod B0 importowany bez zmian; fit npz z B0.
Nulle (każdy wiersz przeskalowany do ||e_i||): perm (błędy TC innych rekordów tej samej grupy szablon×kierunek, bez pkt stałych) K=512;
n4 (zachowana składowa wzdłuż gradientu odczytu, reszta losowo ⟂) K=512; cov (N(0,Σ_akt MLP, Ledoit-Wolf)) K=128; iso K=128.
Statystyka: MSE odczytu TC vs natywny; p-ranga = (1+#{null ≤ TC})/(K+1). Bootstrap blokowy TC − średnia nullu po wierszach (perm, n4), B=4999.
Hipotezy (α=0,01, bez korekty, 3 testy, raportowane wszystkie):
- HN1: p_rank(perm) ≤ 0,01 — błąd specyficzny dla rekordu lepszy niż rozkład błędów TC.
- HN2: p_rank(n4) ≤ 0,01 — korzyść nie sprowadza się do składowej wzdłuż gradientu.
- HN3: p_rank(iso) ≤ 0,01 i p_rank(cov) ≤ 0,01 (oczekiwane; minimum przy K=128 to 0,0078).
Decyzja: HN1 nie → w B zdanie o przewadze nad perm zastąpić „nieodróżnialny od rozkładu własnych błędów TC przy α=0,01”; HN1 tak →
podać p z K=512 zamiast 1/33. HN3 nie → wycofać tezę o orientacji. Wielkość efektu (stosunek do mediany) raportowana zawsze.
Bramki: parytet y_native, y_tc z zapieczętowanym B0 ≤ 2e-3 (pilot: 0,0); ETA ≤ 1,5 h (pilot: 0,82 h, 2,26 s/wariant).
Ograniczenia: ta sama kohorta; jeden artefakt, jeden odczyt; cov szacowana z 128 wierszy FIT (shrinkage).

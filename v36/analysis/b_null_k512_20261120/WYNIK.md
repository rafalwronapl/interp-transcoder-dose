# B-NULL-K512 — WYNIK (20.11.2026), etykieta: TEST odporności nullu na tej samej kohorcie B0 (nie nowe dane)

Bieg: 17:37:58–18:42:24, parytet y_native/y_tc z B0 = 0,0 (bramka 2e-3), tc_mse = 0,12229. Źródło liczb: result.json.
Trafienia = #{null ≤ TC}; p = (1+trafienia)/(K+1); CI = 95% Clopper–Pearson dla (trafienia+1, K+1); klasyczny CP dla (trafienia, K): perm [0; 0,0072], n4 [0,00005; 0,0108], cov/iso [0; 0,0284].

| null | K | trafienia | p_rank | CI 95% p | mediana nullu | TC/mediana | bootstrap blokowy TC−null (B=4999) |
|---|---|---|---|---|---|---|---|
| perm | 512 | 0 | 0,00195 (=1/513) | [0,00005; 0,0108] | 0,1627 | 0,75 | [−0,066; −0,015] |
| n4 | 512 | 1 | 0,00390 (=2/513) | [0,00047; 0,0140] | 0,1490 | 0,82 | [−0,038; −0,016] |
| cov | 128 | 0 | 0,00775 (=1/129) | [0,0002; 0,0424] | 1,651 | 0,074 | — |
| iso | 128 | 0 | 0,00775 (=1/129) | [0,0002; 0,0424] | 1,171 | 0,104 | — |

## Hipotezy (α=0,01, 3 testy bez korekty)
- HN1 (perm): TAK — WSPARTE (jeden model, 64 bloki, kohorta już widziana). Dotyczy dopasowania błędu do własnego rekordu (wymiana w grupie szablon×kierunek). Wg preregu: w B podać p=1/513 zamiast 1/33. Bootstrap CI wyklucza 0 → wniosek nie tylko warunkowy na losowaniach (W3),
  ale nadal na tej jednej kohorcie/artefakcie/odczycie. Zero trafień = maks. rozdzielczość K=512 (klasyczny CP górnie 0,0072).
- HN2 (n4): formalnie TAK wg W1 (p=2/513), co do mocnej tezy NIEROZSTRZYGNIĘTE: wg W2 przedział [0,0005; 0,014] zawiera 0,01 → „na granicy rozdzielczości K=512”;
  bez mocnego zdania, że korzyść wykracza poza składową wzdłuż gradientu. Bootstrap CI wyklucza 0 (TC vs średnia nullu po wierszach, różnica ~0,027 MSE, stosunek 0,82) — nie znosi zastrzeżenia W2; mocniejsze użycie = osobny aneks z większym K i własnym ziarnem.
- HN3 (iso i cov): TAK — WSPARTE (jeden model, kohorta już widziana), oba przy minimum p=1/129; TC ~10–14× lepszy od mediany. Teza o orientacji błędu TC utrzymana; zarzut
  „izotropowy null ignoruje anizotropię” (mail 77) nie potwierdza się na tej kohorcie (cov i perm, p przy minimum rozdzielczości).

## Interpretacja i ograniczenia
Błąd TC jest korzystnie zorientowany względem przypisania błędów TC do innych rekordów grupy (perm), anizotropowego nullu aktywacji (cov) i izotropowego.
Ta sama kohorta B0 (już widziana), jeden artefakt (gemma-3-270m L15), jeden odczyt, dawka 1,0; cov z 128 wierszy FIT (Ledoit-Wolf).
Ziarno (W4): pierwszy kawałek perm używa strumienia bitów identycznego z generatorem nulli B0, ale na permutacje, nie normalne iso —
losowania nie powtarzają perm z B0; nie jest to „całkowicie nowe ziarno”.
Recenzja post: RECENZJA_POST.md (Fable, APPROVED_WITH_FIXES; poprawki 1–6 wprowadzone 20.11).

# RECENZJA_POST — B-NULL-K512 (niezależna, po wyniku; Fable, świeży kontekst, 20.11.2026)

Zakres: PREREG.md, RECENZJA_PRE.md (W1–W4), run.py, result.json, WYNIK.md, B_NULL_DONE, STAN.md, log.txt, FROZEN.json, tag
freeze/b_null_k512/20261120. Status: recenzja Z PRZELICZENIEM (własny skrypt na result.json; bootstrap odtworzony z null_row_sum
i zapieczętowanego y z ext_B). Żadnego pliku poza tym nie zmieniałem.

## WERDYKT: APPROVED_WITH_FIXES

Liczby w WYNIK.md i w polu `analysis` są poprawne i zgodne z surowymi danymi. Decyzje HN1/HN2/HN3 zgodne z preregiem i W1–W4.
Poprawki dotyczą wyłącznie sformułowań i opisu przedziału ufności (lista niżej); żadna nie zmienia rozstrzygnięć.

## Przeliczenie (result.json, tc_mse = 0,122294)

| null | K | trafienia #{null ≤ TC} | p_rank | min nullu | mediana | TC/mediana | CP 95% dla (h+1, K+1) — jak w WYNIK | CP 95% dla (h, K) — klasyczny |
|---|---|---|---|---|---|---|---|---|
| perm | 512 | 0 | 1/513 = 0,00195 | 0,1347 | 0,1627 | 0,752 | [0,00005; 0,0108] | [0; 0,0072] |
| n4 | 512 | 1 | 2/513 = 0,00390 | 0,1210 | 0,1490 | 0,821 | [0,00047; 0,0140] | [0,00005; 0,0108] |
| cov | 128 | 0 | 1/129 = 0,00775 | 1,326 | 1,651 | 0,0741 | [0,0002; 0,0424] | [0; 0,0284] |
| iso | 128 | 0 | 1/129 = 0,00775 | 0,855 | 1,171 | 0,1044 | [0,0002; 0,0424] | [0; 0,0284] |

- Trafienia, p_rank, mediany, stosunki: zgodne z WYNIK.md i z `analysis` co do wszystkich podanych cyfr.
- Bootstrap blokowy (64 bloki, B=4999, seed 0) odtworzony: perm [−0,0662; −0,0155], n4 [−0,0379; −0,0160] — identyczne z `analysis`.
  Dodatkowo (nie w WYNIK): cov [−1,716; −1,352], iso [−1,187; −0,931]; odsetek wierszy z TC < średnia nullu: perm 71%, n4 71%, cov 99%, iso 99%.
- Spójność danych: po 512/512/128/128 wartości, wszystkie skończone i różne; średnia null_row_sum/K równa średniej null_mse (do 1e-9);
  parytet 0,0; tc_mse równe B0. Odległość TC od nullu w SD: perm −4,1; n4 −2,7; cov −11,5; iso −9,2 (zbieżne z prognozą z RECENZJA_PRE).
- Zamrożenie: względem tagu różni się tylko pole `commit` w FROZEN.json; run.py/PREREG/pilot i ext_B bez zmian. Bieg 17:37:58–18:42:24,
  czyli po RECENZJA_PRE (17:35); WYNIK.md 18:46.

## Zgodność z regułami decyzji
- HN1 (perm, p=1/513 ≤ 0,01): TAK; reguła preregu wykonana (podać p z K=512 zamiast 1/33). W3: bootstrap wyklucza 0, zastrzeżenie
  „ta jedna kohorta/artefakt/odczyt” jest w tekście. OK.
- HN2 (n4, p=2/513 ≤ 0,01): TAK wg W1; W2 poprawnie zastosowane — przedział zawiera 0,01 w OBU konwencjach (górna granica 0,0140
  albo 0,0108), więc opis „na granicy rozdzielczości K=512, bez mocnego zdania” jest obowiązkowy i jest w WYNIK.md. Nie dopisano innej
  reguły po wyniku, nie doklejono losowań. OK.
- HN3 (iso i cov, oba 1/129): TAK; „10–14×” zgadza się (1/0,104 = 9,6; 1/0,074 = 13,5). OK.
- W4: zastrzeżenie o ziarnie jest, sformułowane wiernie. OK.
- Nadinterpretacja: akapit „Interpretacja” nie wymienia n4 wśród nulli, wobec których teza jest utrzymana — poprawnie. Dwa miejsca
  zbyt mocne/nieprecyzyjne — poprawki 2 i 3.

## Poprawki (do WYNIK.md; żadna nie zmienia werdyktów hipotez)
1. **Konwencja CI (średnie).** Kolumna „CI 95% p” to Clopper–Pearson liczony dla (trafienia+1, K+1), a nie klasyczny dla (trafienia, K).
   Jest to wariant konserwatywny i dopuszczalny, ale trzeba to napisać wprost i podać obok klasyczny: perm [0; 0,0072],
   n4 [0,00005; 0,0108], cov/iso [0; 0,0284]. Powód: zdanie przy HN1 „CI górnie 0,0108” sugeruje, że także perm ociera się o 0,01 —
   w klasycznej konwencji górna granica to 0,0072 (< 0,01). Dla n4 wniosek W2 jest taki sam w obu konwencjach — dopisać to jednym zdaniem.
2. **„Zarzut odparty” (średnie).** Zmienić na: „zarzut nie potwierdza się na tej kohorcie (cov i perm, p przy minimum rozdzielczości)”.
   Jedna, już widziana kohorta, jeden model i jeden odczyt nie uzasadniają słowa „odparty” bez kwalifikatora.
3. **Etykieta werdyktu (średnie, wymóg AGENTS.md).** Dodać etykietę z dozwolonej listy: HN1 i HN3 — `WSPARTE (jeden model, 64 bloki,
   kohorta już widziana)`; HN2 — `NIEROZSTRZYGNIĘTE` w sensie mocnej tezy (formalnie p ≤ 0,01, ale na granicy rozdzielczości, W2).
   Samo „TAK” nie mówi, jak cytować wynik w artykule B.
4. **Opis perm (niskie).** „korzystnie zorientowany względem rozkładu własnych błędów TC” doprecyzować: null wymienia błędy między
   rekordami w obrębie grupy szablon×kierunek (64 rekordy, po jednym na blok), więc HN1 mówi o dopasowaniu błędu do własnego rekordu
   względem błędów innych rekordów tej samej grupy, nie o dowolnym rozkładzie błędów TC.
5. **HN2 — zakres bootstrapu (niskie).** Dopisać, że bootstrap n4 porównuje TC ze ŚREDNIĄ nullu po wierszach (zmienność bloków), a p-ranga
   z pozycją w rozkładzie losowań; to dwa różne pytania i wykluczenie zera przez bootstrap nie znosi zastrzeżenia W2. Warto też podać
   wielkość efektu: różnica 0,027 MSE (stosunek 0,82), czyli przewaga wyższego rzędu jest mała względem perm (0,75) i cov/iso (0,07–0,10).
6. **Porządkowe (niskie).** (a) result.json, WYNIK.md, RECENZJA_PRE/POST, STAN.md, log.txt są nieśledzone w git — zacommitować, żeby wynik
   dało się cytować commitem. (b) Jeśli HN2 ma być użyte w artykule B mocniej niż „na granicy”, potrzebny osobny aneks z większym K
   i własnym ziarnem (W2) — nie w tym biegu.

## Podsumowanie
Bieg poprawny proceduralnie, liczby odtworzone w całości. HN1 i HN3 spełnione przy maksymalnej rozdzielczości (0 trafień); HN2 spełnione
formalnie (1 trafienie na 512), lecz zgodnie z W2 tylko „na granicy”. Po poprawkach 1–3 dokument nadaje się do cytowania w B.

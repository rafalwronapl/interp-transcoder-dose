# RECENZJA_PRE — B-JAC-DECDIR (niezależna, świeży kontekst, 2026-11-26)

**Werdykt: APPROVED_WITH_CORRECTIONS**

Sprawdzone: selftest `python -I run.py --selftest` → SELFTEST OK. Kierunki (wiersz W_dec / kolumna W_enc, normalizacja, ×‖d_i‖), jtc identyczne z run_jac.jac_tc, cel = site.taylor (JVP post∘mlp), odczyt RB.ys (odejmuje C['base'], więc y to przyrost — spójne z result_001), kohorta R = records(name_blocks()[1]) jak w lead_jac_001 + asercja `_blocks`, dense = sign(jtc)==sign(taylor) z result_001['TEST']['0.01']['y'] (klucze istnieją, n=256), maska ok usuwa sloty bez cechy (tam x=0 → 0==0 sztucznie zgodne), float64→float32 przed modelem OK, wznawianie po slotach OK (F deterministyczne). Bramka HD1 i progi zgodne z PREREG. Czekacz = diff z waiter_h7c.py tylko w stałych; regex `decdir unit [0-9]+/32 ` pasuje do linii (spacja po 32 jest); PY = pełna ścieżka; DONE/STOP zgodne z KOLEJKA_WPIECIE.md.

## Poprawki
1. **PREREG.md:14-15, run.py:58-60 — ramię główne.** Patch i JVP działają w WEJŚCIU MLP L15 (wyjście pre-FFN norm); W_dec[f] żyje w przestrzeni WYJŚCIA tego samego MLP, więc wstawienie go w wejście to kierunek bez uprzywilejowanego związku z cechą (bliżej „losowego kierunku o tej normie”). Odpowiednikiem Der i in. (dekoder cechy wcześniejszej = kierunek w wejściu dalszego enkodera) jest tu kierunek w przestrzeni wejścia TC, czyli ramię **enc**. Zalecam: HD1 liczyć na enc-top jako GŁÓWNE (dec-top doradczo jako „kierunek o normie gęstej, nie-gęsty”) albo dwie bramki z jawną regułą (werdykt CECHY_DZIAŁAJĄ tylko gdy enc-top spełnia; dec raportowane). Zmiana przed zamrożeniem, bez zmiany kodu poza wyborem ramienia w l.58-61 i 64-65.
2. **PREREG.md:28-30** — dopisać powyższe wprost (obecne zastrzeżenie przyznaje problem, ale i tak czyni dec głównym).
3. **run.py:110-114 RESULT.md** — dodać CI enc_top, HD3 rnd, `sign_dec_top_large_target`, `zeros_taylor_dec_top`, `n_*` (są w analysis, brak w raporcie auto) i oba ramiona HD2, jeśli pkt 1 przyjęty.
4. **run.py:64-65 HD2** — średnia dec-top jest po (slot×rekord) z maską ok, gęsta po rekordach: wagi rekordów różnią się, gdy rekord ma <4 cechy. Doradcze, ale dopisać w PREREG albo ważyć per rekord (średnia po slotach, potem po rekordach).
5. **run.py:75-77** — mediana |taylor| liczona łącznie; OK, ale analogicznie dodać dla ramienia głównego, jeśli pkt 1.
6. **Wpięcie** — brak FROZEN.json i wpisu w tools/queue_chain.py (stan oczekiwany); zamrozić PO poprawkach 1-3, potem DRY=1 i check_graph wg KOLEJKA_WPIECIE.md.

Brak błędów unieważniających bieg (kształty, typy, wznawianie, porównanie z result_001 poprawne).

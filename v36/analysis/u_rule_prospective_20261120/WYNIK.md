# U-RULE — WYNIK (2026-11-26; K1 i K2 zakończone)

Reguła (PREREG, zamrożone `freeze/u_rule/20261120`, commit 5113ed29e): metoda z najmniejszą średnią energią błędu w U (top-8 SVD natywnych delt FIT, bez etykiet odczytu) = prognoza najlepszej metody w odczycie she−he. Prognozy zamrożone przed odczytem szkody (`FROZEN_PRED.json`, tag `freeze/u_rule_pred/aff/20261120`, commit 5aded5a37).

## K1 (GŁÓWNA: gemma-2-2b L22, B0; taylor/tc/ridge/zero) — `CZĘŚCIOWO`, advantage=false
Źródło: `score_g2.json`, `predictions_g2.json` (FROZEN_PRED commit 874b864af5). Trafienia top-1: U 4/6 (pudła: 0,25 najlepszy tc, U wskazuje taylor; 0,5 najlepszy ridge, U wskazuje tc), ‖e‖² 4/6, losowe Haar-8: średnia 4,165, p95 5; wszystkie 200 losowań ≥4, U na dole rozkładu (rand_p_rank=1,0). Losowa 8-wym. podprzestrzeń w d=2304 praktycznie odtwarza ranking ‖e‖² (to samo co ‖e‖² w 5/6 dawek w 200/200) — nie jest niezależną kontrolą. U systematycznie faworyzuje tc (E_U/E_tot tc ≈0,08–0,10 vs ridge 0,07–0,29).
Ślepota: wynik ext_B gemma-2 istniał od 22.11 12:43, predykcje 26.11 10:32 — zdanie „nikt go nie widział” nieweryfikowalne; ślepota opiera się na zamrożonym 20.11 deterministycznym predict.py bez etykiet na wejściu (rangi w log.txt 25.11 = 26.11).
Łącznie 0/2 kohort z przewagą → brak tezy o wyborze metody bez etykiet.

## K2 (POMOCNICZA, NIEŚLEPA: wariant afiniczny B0, gemma-3-270m L15; 6 metod) — `CZĘŚCIOWO` 4/6
Zastrzeżenie: analityk widział rel_rms tej kohorty (WYNIK.md ext_B_affine) przed PREREG; tc/taylor/ridge to dane tropu. To retrospektywny test z zamrożonym kodem.

| dawka | najlepsza w odczycie | prognoza U | prognoza ‖e‖² | Spearman U / ‖e‖² (6 metod) |
|---|---|---|---|---|
| 0,05 | taylor | taylor ✓ | taylor ✓ | 0,26 / −0,09 |
| 0,1 | taylor | taylor ✓ | taylor ✓ | 0,26 / −0,09 |
| 0,25 | taylor | taylor ✓ | taylor ✓ | 0,60 / −0,09 |
| 0,5 | tc (0,349) | tc_aff (0,393) ✗ | taylor ✗ | 0,89 / −0,26 |
| 1,0 | tc (0,094) | tc_aff (0,119) ✗ | ridge ✗ | 0,94 / 0,43 |
| 2,0 | tc_aff | tc_aff ✓ | tc_aff ✓ | 0,94 / 0,77 |

Trafienia top-1: U 4/6 (P(≥4/6 | losowo z 6) = 0,0087 — baza nieadekwatna: dawki zależne, 0,05 i 0,1 mają identyczne rangi), ‖e‖² też 4/6, losowe podprzestrzenie Haar-8: średnio 3,6, p95 = 4 → **brak przewagi nad kontrolami w kryterium top-1** (`advantage=false`). Opisowo pełna ranga: U zgodniejsza ze szkodą niż ‖e‖² w każdej dawce (Spearman 0,26–0,94 vs −0,26–0,77). Chybienia U: afiniczny skip zmniejsza błąd w U, a szkodzi odczytowi bardziej niż tc bez skipu (dysocjacja widziana już w ext_B_affine: tc_aff lepszy wektorowo, gorszy w odczycie) — przy 0,5–1,0 U nie odróżnia tc od tc_aff (różnica rel_rms 0,025–0,044).

Uwaga do tropu: „‖e‖² 0/6” w tc_u dotyczyło porządku, nie top-1 — w top-1 na danych tropu ‖e‖² trafia 3/6 (taylor przy 0,05–0,25), U 6/6.

## Interpretacja
Pełna ranga U zgadza się ze szkodą lepiej niż ‖e‖² (opisowo; tc/taylor/ridge to dane tropu, nowe tylko tc_aff/tc_aff_small/zero), a nieprerejestrowany żal wyboru wynosi 0,011 (U) wobec 0,192 (‖e‖²), ale w zamrożonym kryterium top-1 na K2 nie bije kontroli; nie wolno jej ogłaszać jako „wyboru metody bez etykiet” (K1 też bez przewagi). Repairability (E041/tc_u H3) bez zmian.

## Ograniczenia
K2 nieślepe; jeden odczyt, 64 bloki, 6 dawek zależnych; U zdominowane dużymi dawkami; top-1 bez marginesu (0,25: taylor vs tc CI [−0,13; 0,04]; bootstrap blokowy U ≥5/6 w 0,2% prób); prosta heurystyka „taylor do 0,25, potem tc” daje 5/6. ANEKS_U1 (przed K1): teza o U tylko przy advantage=true.

Recenzja: Fable (niezależne przeliczenie K2) — `RECENZJA.md` — APPROVED_WITH_CORRECTIONS, przeliczenie zgodne co do bitu; U1–U5 wprowadzone (ANEKS_U1, WYNIK).

Recenzja K1: Claude (niezależne przeliczenie) — `docs/audyty_2026-11-26/RECENZJA_URULE_DECDIR.md` — liczby potwierdzone, APPROVED_WITH_CORRECTIONS.

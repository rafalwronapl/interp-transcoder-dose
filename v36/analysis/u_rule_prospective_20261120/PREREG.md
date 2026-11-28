# U-RULE — prospektywny test reguły wyboru metody bez etykiet odczytu (PREREG, 20.11.2026)

Źródło tropu: `docs/audyty_2026-11-20/PRZEGLAD_FABLE_PROGRAM_WIECZOR.md` §5.1/pkt 8; eksploracyjnie w `analysis/fable_leads_20261120/tc_u/result.json`
średnia energia błędu w U porządkuje tc/taylor/ridge zgodnie ze szkodą odczytu w 6/6 dawek, zwykły błąd wektorowy w 0/6 (B0, gemma-3-270m L15).

## Reguła (zamrożona)
U = top-8 prawych wektorów singularnych natywnych delt FIT (wszystkie dawki razem, bez centrowania), dokładnie jak `tc_u.py::fit_U`
(bloki FIT, rozłączne z TEST; ŻADNYCH etykiet odczytu). Dla każdej dawki c i metody m na rekordach TEST:
E_U(m,c) = średnia ‖P_U(pred_m − native)‖². **Prognoza: metoda o najmniejszym E_U jest najlepsza w odczycie** (najmniejsze rel_rms she−he
względem natywnego Δ; równoważnie najmniejsze MSE). Zapisywana jest też pełna ranga.

## Kohorty i metody
- **K1 (GŁÓWNA, ślepa): gemma-2-2b L22, transkoder Gemma Scope, kohorta B0** (te same bloki/rekordy co `analysis/ext_B_20261119/run.py`).
  Metody: taylor, tc, ridge, zero (4). Szkoda odczytu pochodzi WYŁĄCZNIE z zamrożonego, osobnego biegu ext_B gemma-2-2b
  (`analysis/ext_B_20261119/result_gemma-2-2b.json`, krok nocny `b_g2`), który w chwili zamrożenia NIE istnieje (nikt jej nie widział).
  Ridge odtworzony regułą `fit_stage` (λ=0,01, per szablon, x/rms) na blokach FIT; konwencja wejścia tc = `Site.choose_conv` na FIT.
- **K2 (POMOCNICZA, NIE ślepa): wariant afiniczny B0, gemma-3-270m L15** (`analysis/ext_B_affine_20261120`). Metody: taylor, tc, tc_aff,
  tc_aff_small, ridge, zero (6). **Zastrzeżenie: wyniki odczytu tej kohorty są w jej `WYNIK.md` i analityk (Claude) je widział przed
  napisaniem PREREG.** Tc/taylor/ridge na tej kohorcie to te same dane co trop. K2 jest więc testem retrospektywnym z zamrożonym kodem,
  nie prospektywnym; nowa informacja to tylko pozycja tc_aff/tc_aff_small. Nie liczy się do werdyktu głównego.

## Liczba prognoz, próg, kontrole
- 6 dawek (0,05; 0,1; 0,25; 0,5; 1,0; 2,0) → 6 prognoz top-1 na kohortę.
- **Kryterium sukcesu K1: trafienia top-1 ≥ 5/6.** Bazowo (losowy wybór z 4 metod, p=1/4): P(≥5/6) = 0,0046. K2: ten sam próg (p=1/6).
- Kontrole (prognozy zapisane razem z regułą, przed odczytem szkody): (a) zwykły błąd wektorowy E_tot = średnia ‖e‖²;
  (b) 200 losowych podprzestrzeni Haar wymiaru 8 (te same dla wszystkich metod i dawek w kohorcie, seed 20261121) → rozkład liczby trafień.
  Przewaga reguły U: trafienia_U > trafienia_tot ORAZ trafienia_U > p95 rozkładu Haar (opisowo, nie warunek sukcesu).
- Wtórnie (opisowo): Spearman pełnej rangi E_U vs rel_rms per dawka; to samo dla E_tot.
- Werdykt K1: `WSPARTE (małe n)` (≥5/6), `CZĘŚCIOWO` (4/6), `NIE WSPARTE` (≤3/6). Jedna kohorta, jeden odczyt.

## Procedura (oddzielne skrypty)
1. Zamrożenie PREREG.md, predict.py, score.py (commit + tag `freeze/u_rule/20261120`), selftest score.py.
2. `predict.py --cohort aff` (lekki, 270M) i `predict.py --cohort g2` (gemma-2-2b strumieniowo; krok LEKKI, czeka na wolne ≥6 GiB):
   liczy tylko predykcje warstwy i energie, NIE liczy szkody odczytu (`ys`), zapisuje `predictions_<k>.json`.
3. sha256 predictions_*.json do `FROZEN_PRED.json`, commit + tag `freeze/u_rule_pred/<k>/20261120` — PRZED wczytaniem szkody.
4. `score.py --cohort k` sprawdza sha z FROZEN_PRED.json, dopiero potem czyta y z wyniku ext_B, liczy trafienia → `score_<k>.json`.
   K1 liczony po zakończeniu `b_g2` (nie wcześniej). Kontrola zgodności: vec_mse z predict vs vec_mse w wyniku ext_B
   (rozbieżność >1% → odnotować z flagą; werdykt zostaje).

## Ograniczenia z góry
Jeden odczyt (she−he), 64 bloki TEST; dawki nie są niezależne; U zdominowane przez duże dawki (jak w tropie); K2 niezaślepione.

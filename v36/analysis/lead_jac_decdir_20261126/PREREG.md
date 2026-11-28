# B-JAC-DECDIR — edycja wzdłuż kierunków cech transkodera vs gęsta różnica dawcy (PREREG, 2026-11-26, przed biegiem)

Etykieta: **TEST** (pierwsze policzenie J_TC·δ dla δ = kierunek cechy na tej kohorcie). Plan: `analysis/lead_jacobian_edges_20261120/KOLEJKA_WPIECIE_decdir.md`;
źródło: docs/audyty_2026-11-26/FABLE_STAN_UNIKALNOSC_B.md §3 p.3; decyzja C 26.11 (docs/KIERUNKI_WSZYSTKIE_2026-11-26.md, kierunek B).

**Pytanie.** lead_jac_001: dla gęstej edycji δ = c·(dawca − odbiorca) zgodność znaku odczytu J_TC·δ vs natywny JVP = 60,2% [52,3; 67,6].
Der i in. (arXiv 2606.28548 §6.4) raportują znak ~100% dla edycji wzdłuż kierunku dekodera cechy (krawędź cecha→cecha, SAE, Qwen2.5-7B-Instruct).
Czy rozbieżność wynika z typu edycji?

**Ustawienie** identyczne z lead_jac_001 (import zamrożonych `run_jac.py` / `ext_B_20261119/run.py`): gemma-3-270m L15, transkoder GS2 16k l0_medium
bez skipu (with_gain), kohorta TEST B0 = 64 bloki × 2 szablony × 2 kierunki = 256 rekordów, odczyt she−he przez dalszy przebieg; asercja tej samej kohorty co result_001.json.

**Edycja.** Dla rekordu i i cechy f aktywnej w z_i (pre > próg): δ_i = c·‖d_i‖·u_f, ‖u_f‖ = 1 (ta sama norma co gęsta edycja lead_jac_001 przy tej samej dawce).
Ramię **enc (GŁÓWNE)**: u_f = W_enc[:,f]/‖·‖ (kierunek cechy w przestrzeni wejścia TC). Ramię **dec (DORADCZE)**: u_f = W_dec[f]/‖W_dec[f]‖ (dosłownie plan).
Uzasadnienie (RECENZJA_PRE pkt 1–2): patch i JVP działają w wejściu MLP L15, a W_dec[f] leży w przestrzeni WYJŚCIA tego MLP — wstawiony w wejście nie ma uprzywilejowanego związku z cechą. U Der i in. dekoder cechy wcześniejszej to kierunek w wejściu dalszego enkodera; tu odpowiada mu kierunek w przestrzeni wejścia TC (enc).
Cechy na rekord: 4 aktywne o największej aktywacji (top) + 4 losowe aktywne spoza top (rnd; ziarno 20261126). Brak cechy → slot pominięty.
Dawki: 0,01 (główna, liniowa wg lead_jac_001) i 0,02 (kontrola liniowości). Predyktory: `jtc` = ((δ W_enc) ⊙ m(z)) W_dec (zamrożona maska), cel `taylor` = natywny JVP.

**Bramka TWARDA HD1** (dawka 0,01, ramię enc, top-4 łącznie, bootstrap blokowy po 64 blokach, 4 999, CI 95%), zgodność znaku jtc vs taylor:
- CI lo ≥ 90% → **CECHY_DZIAŁAJĄ**: „J_TC odtwarza znak dla kierunków cech, zawodzi dla gęstych edycji” (zgodne z Der i in.);
- CI hi ≤ 70% → **NIE_ZALEŻY_OD_TYPU_EDYCJI**: rozbieżność z Der i in. nie wynika z typu edycji (wtedy kandydat: inny obiekt — odczyt przez nieliniowy sufiks, nie preaktywacja cechy);
- inaczej → NIEROZSTRZYGNIĘTE.
**Raportowane z CI (DORADCZE):** HD2 różnica top − gęsta (60,2%) dla obu ramion, ważona per rekord (średnia po cechach rekordu, potem po rekordach; para blokowa); rel_rms(jtc, taylor) dec-top; zgodność dla rnd (dec, enc) i enc-top;
liniowość rel_rms(y(0,02), 2·y(0,01)) < 0,05; zgodność na celach z |taylor| ≥ mediana (oba ramiona) (znak bliskich zera celów to szum); liczba zer.

**Prognoza (Claude, przed biegiem):** CECHY_DZIAŁAJĄ 25%, NIE_ZALEŻY 30%, NIEROZSTRZYGNIĘTE 45%; enc-top > gęsta o > 0 pp: 65%.

**Ograniczenia z góry.** Jeden model (270M), jedna warstwa, jeden odczyt, jeden TC; Der i in. mierzą krawędź cecha→cecha (preaktywacja cechy dalszej),
my — cecha→odczyt przez nieliniowy sufiks; kierunek dekodera wstawiany w wejście tej samej warstwy jest obiektem innym niż u Der (tam dekoder cechy wcześniejszej
w strumieniu resztkowym). Wynik dotyczy typu edycji w tej komórce, nie poprawności pracy Der i in.

**Wykonanie.** 32 jednostki (2 dawki × 2 ramiona × 8 slotów), zapis result.json po każdej, wznawialny; linia postępu `decdir unit k/32 ` (sonda pilot_gate);
BelowNormal, 2 wątki, pauza gdy wolne RAM < 1,5 GiB (ram_wait z run_jac). Szac. < 30 min, RAM < 3 GiB; limit pilota 1 h. Koniec: out/RESULT.md (auto), WYNIK.md + recenzja post.
Selftest: `python run.py --selftest` (syntetyczny TC, bez modelu) — PASS 2026-11-26.

Poprawki po recenzji przedstartowej (RECENZJA_PRE.md, APPROVED_WITH_CORRECTIONS): pkt 1–5 wprowadzone 2026-11-26 przed zamrożeniem.

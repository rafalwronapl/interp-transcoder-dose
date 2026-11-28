# PREREG B-NATCMP (25.11.2026) — silniejszy natywny komparator przy dużych dawkach: IG k-punktowy i Taylor 2. rzędu vs TC, z kosztem

Etykieta: `TEST`. Zamrożenie = commit + tag `freeze/B_natcmp/20261125` (`FROZEN.json`). Kod: `cmp.py` (importuje zamrożone
`analysis/B_wide_20261121/run.py`, `tier3.py`, `analysis/ext_B_20261119/run.py` + `extlib.py` bez zmian). Prognozy: `PROGNOZY.json`.
Czekacz: `tools/waiter_bnatcmp.py` (klucz `bnatcmp`) — **nie wpięty** (`KOLEJKA_WPIECIE.md`); kolejka teraz: B-WIDE2 (koniec ~26.11 5:00).

## 1. Po co (zarzut recenzenta)
Artykuł B porównuje TC z Taylorem 1. rzędu (JVP). Przy dużych dawkach (c ≥ 0,5) Taylor przegrywa z TC w 11/12 komórek B-WIDE — ale to najsłabszy
natywny komparator. Recenzent zapyta: czy tańsza od TC lub porównywalna **metoda natywna wyższego rzędu** (IG kilkupunktowy, Taylor 2. rzędu)
nie zamyka tej luki? Jeśli tak, wniosek „przy dużej dawce TC” trzeba zawęzić do „TC wśród metod jednego JVP / bez dostępu do f”.
Uczciwie z góry: IG wzdłuż prostej ścieżki z k → ∞ jest **dokładnie** natywną zmianą Δf (tw. podstawowe rachunku całkowego), a samo Δf kosztuje
jedno przejście f. Pytanie nie brzmi więc „czy da się przewidzieć Δf natywnie” (tak, liczbą przejść ~1), tylko: **przy jakim k metoda
oparta tylko na jakobianach f (IG zwraca tu wektor Δf, nie atrybucję po cechach) dorównuje TC i ile to kosztuje** — to jest porównanie, którego brak zarzuca recenzent.

## 2. Komórki (z góry; wszystkie testowalne w B-WIDE, `result_T123.json`)
Po jednej na model (najsilniejsza zmiana rankingu R=TAK) + jedyna komórka z R=PRZEGRANA jako kontrola negatywna:
gemma-3-270m L15 pronoun; gemma-3-1b-pt L22 capital; gemma-2-2b L22 sva; Qwen3-0.6B L22 capital; **Qwen3-0.6B L22 ioi** (komórka trudna dla TC: R=PRZEGRANA); Llama-3.2-1B L14 ioi.
N = 6 (5 modeli, 4 rodziny). Rekordy, SEED, FIT/TEST (128/256), operator (z_c = z + c(z_d − z), wejście MLP, ostatni token), TC i konwencja G1,
ridge (FIT, per szablon × dawka, λ=0,01), G4 — **identyczne z B-WIDE** (zamrożone funkcje). Llama: TC jak w T3 (zastrzeżenie ANEKS_TIER3 §3; czułość bez Llamy).
Ujawnienie: wszystkie 6 komórek i ich wyniki Taylor/TC/ridge/zero były oglądane (B-WIDE); **nowe są tylko IG4, IG8, HVP2 i koszty**. Wybór komórek
(najsilniejsza R) faworyzuje komórki, w których Taylor przy c=1 jest najgorszy — to test najtrudniejszy dla TC (łatwo go pobić), co jest celowe dla zarzutu.

## 3. Metody (wszystkie przewidują zmianę wyjścia podwarstwy MLP; ocena przez natywną resztę modelu → zmiana odczytu, jak B-WIDE)
- Taylor 1. rzędu: J(z)·v, v = c·d (zamrożony `Site.taylor`).
- **IG-k** (k = 4, 8): Σ_j (1/k)·J(z + t_j v)·v, t_j = (j − ½)/k (reguła środkowa; k JVP). Kod `ig`.
- **HVP2** (Taylor 2. rzędu): J(z)v + ½ vᵀH(z)v (druga pochodna kierunkowa, jvp∘jvp). Kod `hvp2`.
- TC, ridge, zero — jak B-WIDE (zero: Δy = 0 z definicji, bez forwardu).
- **Koszt**: (a) teoretyczny, w przejściach podwarstwy f: natywne 1 f; Taylor 1 JVP; IG-k k JVP; HVP2 1 JVP + 1 JVP 2. rzędu; TC 2 przejścia TC i 0 f;
  ridge 1 mnożenie + 128 natywnych Δ FIT; (b) zmierzony czas ściany (mediana 3 powtórzeń; IG/HVP 1 powtórzenie) na partii 256 rekordów TEST,
  CPU, ta sama liczba wątków. Koszt dalszego odczytu (forward reszty modelu) jest wspólny dla wszystkich metod i raportowany osobno.

## 4. Hipotezy i kryteria (procent z CI, zasada C)
Metryka: rel_rms(metoda) względem natywnej zmiany odczytu; kontrast sparowany na komórce, bootstrap blokowy B=4999, CI 95%. Komórka „TAK”, gdy CI hi < 0.
Odsetek komórek TAK wśród testowalnych (G2/G3 jak B-WIDE), przedział Wilsona 95%. Klasa: **WSPARTE (małe n)**, gdy dolna granica ≥ 50%;
**OBALONE**, gdy górna < 50%; inaczej **NIEROZSTRZYGNIĘTE**. Przy n = 6: WSPARTE wymaga 6/6, OBALONE 0/6 (jawne: test ma małą moc na klasę pośrednią).
- **H1 (główna):** IG4 ma niższy rel_rms niż TC przy c = 1. Prognoza p = 0,85/komórkę.
- **H2:** IG8 < TC przy c = 1. p = 0,9.
- **H3:** HVP2 < TC przy c = 1. p = 0,55.
- Opisowo (bez klasy rozstrzygającej): IG4 < Taylor przy c = 0,05; IG4/IG8 < TC przy c = 2; IG4 < ridge przy c = 1; średni rel_rms po 6 dawkach dla każdej
  metody (krzywa dawka × metoda) i front „błąd vs koszt”; rel. błąd wektorowy (przed odczytem).
- Wariant GŁÓWNY = wszystkie 6 komórek (z Qwen ioi, gdzie IG<TC jest niemal pewne — rec. Opus M3); czułość: bez Qwen ioi (n=5: WSPARTE wymaga 5/5), bez Llamy; Brier prognoz.
Interpretacja z góry: **H1 WSPARTE** → w tekście B: „przewaga TC przy dużej dawce dotyczy metod jednego JVP; IG z 4 JVP (≈ 8 przejść f) jest
dokładniejszy; TC pozostaje jedyną z badanych metod bez dostępu do f i najtańszą po wytrenowaniu”. **H1 OBALONE** → TC bije także IG4 (silniejsza teza).
NIEROZSTRZYGNIĘTE → raport k/n z CI, bez wniosku ogólnego.

## 5. Czas, pamięć, uruchomienie
Z logów B-WIDE (cała komórka z nullem perm): 270m ~5 min, 1b ~11, 2b ~22, Qwen ~12 ×2, Llama ~27 → ~90 min; tu bez nulla perm i bez odczytów FIT dla wyboru,
ale +3 delty odczytu na dawkę i IG/HVP na 256 rekordach → **szacunek 1–2 h** (recenzja: realnie ~1–1,5 h), limit 3 h (pilot_gate ×1,5 = 4,5 h), 36 jednostek (komórka × dawka), pilot 6.
RAM: jak B-WIDE T2 (gemma-2-2b) ≥ 7 GiB wolne; jeden ciężki krok naraz. Zapis atomowy po jednostce (`units/`), wznowienie. TC Llama/Qwen już na dysku (T3).
Błąd G1/G4 w którejkolwiek komórce zatrzymuje bieg (komórki były testowalne w B-WIDE). Kolejność: gemma-2-2b najpierw (pilot mierzy najwolniejszy model). vec_rel = ‖Δ_metoda − Δ_nat‖/‖Δ_nat‖ (Frobenius po partii).
Selftest (`--selftest`, bez modelu, zabawkowe MLP): IG → Δf przy k → ∞, monotonicznie w k; HVP2 dokładny dla f kwadratowej; IG = Taylor dla f liniowej;
Wilson/klasy; analiza na syntetycznych jednostkach — PASS (25.11). Brak forwardów modelu przed zamrożeniem (RAM zajęty przez B-WIDE2).

## 6. Ograniczenia
6 komórek wybranych z wiedzą o wynikach Taylor/TC; jeden operator (interpolacja na wejściu MLP); ostatni token; IG tylko po prostej ścieżce od odbiorcy
(punkt bazowy = odbiorca, nie zero); koszt czasu ściany zależy od CPU/wątków (raportujemy też koszt teoretyczny); dla Llamy wejście TC nie jest
przeciwobrazem z_c przy c ∉ {0,1} (B-WIDE2 to naprawia osobno).

## 7. Recenzja przed zamrożeniem
`RECENZJA_OPUS.md` (świeży agent Opus, PO_POPRAWKACH, 0 BLOCKER/HIGH): M1 kolejność komórek — PRZYJĘTE; M2 wpisy WAITER/PREV e3b — PRZYJĘTE (KOLEJKA_WPIECIE.md); M3 status Qwen ioi — PRZYJĘTE (wariant główny jawny); L1, L2, L4–L7 — PRZYJĘTE; L3 (SEED nieużywany) — bez zmiany.

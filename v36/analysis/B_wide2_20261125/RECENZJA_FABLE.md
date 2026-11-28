# Recenzja Fable (świeży kontekst) — B-WIDE2 przed zamrożeniem, 25.11.2026

Zakres: `PREREG.md`, `PROGNOZY.json`, `KOLEJKA_WPIECIE.md`, `bwide2.py`, `tools/waiter_bwide2x.py` (+ `waiter_guard.py`, `pilot_gate.py`,
`finish.py`) na tle zamrożonych `B_wide_20261121/{run.py,tier3.py}` i `ext_B_20261119/{run.py,extlib.py}`.
Bez forwardów modeli. Nie zmieniałem żadnego pliku poza tą recenzją. Recenzja z przeliczeniem (nie doradcza).

## Co sprawdziłem i przeliczyłem
- `bwide2.py --selftest`: PASS.
- Własny skrypt na `result_T123.json` (28 komórek, 12 testowalnych): reguła przeniesiona (Taylor c ≤ 0,25, TC c ≥ 0,5) bije najlepszą stałą
  post hoc w **10/12** (przegrane: Qwen L22 ioi −0,297, gemma-2 L22 pronoun −0,069; najmniejsza wygrana +0,056). R 11/12, U 11/12, P 7/12,
  Taylor<TC przy 0,05 12/12, TC<Taylor przy 1 11/12, ridge<TC przy 1 4/12. LOMO: jedna i ta sama reguła we wszystkich foldach. Zgodne z PREREG §1.
- Wilson: 11/12 → [64,6; 98,5], 10/12 → [55,2; 95,3], 4/4 → [51,0; 100], 3/4 → [30,1; 95,4], 3/3 → [43,9; 100]. Próg WSPARTE w praktyce:
  n = 15 wymaga k ≥ 12, n = 18 wymaga k ≥ 14; OBALONE: n = 15 → k ≤ 3, n = 18 → k ≤ 4.
- HF (rewizje przypięte w kodzie, listing plików): wszystkie ścieżki istnieją. Gemma Scope 2 1B: L7, L17 `l0_medium`; 270M: L9, L12 `l0_medium`;
  gemma-2-2b `width_16k`: reguła L0 daje L13→48, L22→68 (jak T2), L17→60, L20→52, L24→59 (L24 ma 9 wariantów); Llama `layer_{9,11,12,15}.safetensors`
  po 1,08 GB; Qwen `layer_{20,23,24,26}.safetensors` po 0,67 GB. Lokalnie są: Llama L10/13/14, Qwen L22, gemma-2 L13/L22, gemma-3-1b L13/L22.
- Kandydaci nieużyci: rozłączni z T1/T2 (1b 13, 22; 270m 15; g2 13, 22) i z **wszystkimi** kandydatami T3 (Llama 8, 10, 13, 14; Qwen 14, 18, 22, 25).
  W plikach śledzonych przez git nie ma kodu używającego tych warstw TC (tylko README źródeł). Przeszukanie plików nieśledzonych nie skończyło się
  w czasie recenzji.
- `analyze_all()` przeszło na sucho na kopii `units_T3` w katalogu tymczasowym (plan sztuczny, z komórkami extra i testem domykającym):
  `result.json` powstaje, klucze i typy poprawne, ~40 s na komórkę (22 komórki ≈ 15 min na końcu biegu).
- Czasy z logów B-WIDE: Llama L10 capital 51 min (pilot T3: 520 s/jedn.), L13 sva 46, L14 25–27; Qwen L22 12–16; gemma-2 L13 66–111, L22 21–42;
  gemma-3-1b L13 49–63, L22 11–21; 270m ~3–4 min.

## Odpowiedzi na pięć pytań
1. **Site3R/collectR/equivR** — poprawne. `XB.predictions` dostaje `C['z'] = r`, `C['d'] = r_dawcy − r`; natywne = mlp(norm(r + c·d)) − mlp(norm(r)),
   Taylor = JVP mlp∘norm, TC = `tc_raw(r_c) − tc_raw(r)` (dokładne wejście, bez `to_resid`), ridge na c·Δr. `ys` wstawia Δ na wyjściu MLP i używa
   tylko `cache/ampid/base` — bez zmian. `choose_conv`, `fit_stage`, `run_cell` nie łamią się: klucze, dtype (float32), liczba wierszy zgodne;
   `rows_s` jest ustawiane, ale nieużywane. Podmiany `XB.collect`/`BW.equiv_check` łańcuchują się poprawnie dla Gemmy i Qwena.
   Zastrzeżenia: M1, M2 niżej.
2. **Selekcja/plan** — bez przecieku z TEST: `select_model` bierze tylko rekordy FIT i tylko sygnał natywny; `plan_rule` jest deterministyczna
   i zgodna z PREREG §2 (dobór do 18, najwyżej 8, kolejność FILL_ORDER × READOUTS). Zastrzeżenie o niezależności: M3.
3. **Kryteria** — `classify`, `cell_flags` (UT = punktowo, najlepsza stała z czterech metod), `cluster_ci` (losowanie modeli, percentyl, 9999)
   zgodne z PREREG §4. Zastrzeżenia: M4, M5.
4. **Czekacz** — fazy, liczba jednostek dla `pilot_gate` (`(komórki + nietestowalne + 4) × 6` = `units_total`), sonda `units*/*.json` (nie łapie
   `units/fit/`), ścieżki DONE/FAIL przez `finish` i `waiter_guard` poprawne. PILOT_OVER (rc 3) → FAIL, brak `result.json` → FAIL.
5. **Ryzyko zmarnowania godzin** — ścieżki HF i katalogi lokalne w porządku; główne ryzyka to dysk (M6) i zapas pilota (L1).

## Znaleziska

Brak BLOCKER i HIGH.

### MEDIUM
**M1. G4 dla Site3R nie sprawdza kopii normy na danej warstwie.** `bwide2.py:92–93` — `zs = site.norm(r + d)` pochodzi z tej samej skopiowanej normy,
której używa `f`, więc test jest samozgodny; zgodność norm(r_dawcy) z prawdziwym z_dawcy sprawdza tylko `adapter_test` (L13, 8 rekordów).
Poprawka: w `equivR` ustawić `P.ZSET = {site.L: (C['z_norm'] + C['d_norm'])[:n]}` (prawdziwe z dawcy z `collectR`); wtedy G4 w każdej komórce
porównuje f(r + d) − f(r) z pełnym forwardem na prawdziwym wejściu MLP. Zdanie w PREREG §3 („G4: … == pełny forward z wejściem MLP = norm(r + d)”)
dopasować.

**M2. PREREG §3 sugeruje, że przy c = 1 nic się nie zmienia; zmieniają się trzy predyktory.** `PREREG.md:36–37, 43`, docstring `bwide2.py:7–8`.
Identyczna jest ingerencja i natywne Δ. Inne są: (a) wejście TC — w B-WIDE `to_resid` dawało kierunek dawcy w skali rms **odbiorcy**, teraz
prawdziwe r_dawcy; (b) Taylor — JVP przez normę w kierunku Δr zamiast JVP samego MLP w kierunku Δz; (c) ridge — na Δr zamiast Δz (przy ≤ 64
wierszach na szablon i 2048 wymiarach wynik zależy od współrzędnych). Poprawka: dopisać to w §3 i w opisie testu domykającego („przed/po”
przy c = 1 też nie jest tym samym pomiarem); autor może chcieć przejrzeć prognozę `blad_TC_c1_zmiana_mniejsza_niz_0.02_w_4_z_4 = 0.9`
(`PROGNOZY.json:17`) przed zamrożeniem.

**M3. „Świeże komórki” są zależne od obejrzanych.** `PREREG.md:29–30, 71–74`. Kandydaci to m.in. warstwy sąsiadujące z mierzonymi (Llama L11/L12
między L10 a L13, Qwen L23 obok L22) na tych samych rekordach TEST. Poprawka: (a) w §7 napisać wprost, że to replikacja na sąsiednich warstwach
tych samych modeli, a nie niezależne potwierdzenie; (b) dodać z góry czułość „nowe pary (model, odczyt)” — 8 par bez komórki testowalnej
w B-WIDE (Qwen pronoun, sva; gemma-2 ioi; gemma-3-1b pronoun, sva, ioi; 270m sva, ioi) — jako czwarty wariant w `analyze_all`
(`bwide2.py:235–236`), raportowany k/n z CI.

**M4. H-UT jest rozstrzygane punktowo, bez niepewności w komórce.** `bwide2.py:215`, `PREREG.md:50–51`. R i U używają CI blokowych, UT porównuje
dwie średnie; w B-WIDE marginesy wygranych to 0,056–0,326. Poprawka: zostawić definicję, ale zapisać z góry opisowo margines na komórkę i jego
CI blokowe (jednostki mają `y` per rekord, więc to tania analiza) oraz liczbę komórek z CI < 0. Dopisać w §7, że UT jest w dużej mierze
konsekwencją R (reguła bije stałego Taylora ⇔ TC lepszy średnio dla c ≥ 0,5; stałe TC ⇔ Taylor lepszy średnio dla c ≤ 0,25) — to nie dwa
niezależne dowody.

**M5. Etykieta werdyktu nie spełnia reguły labu dla małego n.** `bwide2.py:207–210`, `PREREG.md:47`; `AGENTS.md` (rygor 20.11): przy n < 30
jednostek niezależnych — `WSPARTE (małe n)`. Tu niezależnych jednostek jest 5 (modele), a werdykt formalny opiera się na Wilsonie, który sam
PREREG nazywa optymistycznym. Poprawka: `classify` zwraca `WSPARTE (małe n)`; w §4 jedno zdanie z góry, jak brzmi wynik, gdy dolna granica
CI klastrowego jest < 50% (np. „WSPARTE (małe n; CI po modelach obejmuje 50%)”).

**M6. Dysk C: 17 GB wolnego, pobrania do ~8,3 GB.** `PREREG.md:67`, `bwide2.py:168–169`. Maksimum: Llama 4 × 1,08 + Qwen 4 × 0,67 + gemma-2
3 × 0,30 + gemma-3 ≈ 8,3 GB; równolegle pisze E3. Brak miejsca w `--select` kończy się FAIL_SELECT (bez straty godzin), ale w `--run` zerwie
bieg na zapisie jednostki. Poprawka: w `do_select` przed pobieraniem `shutil.disk_usage(MODELS).free ≥ 12 GB`, inaczej `SystemExit` z komunikatem;
w PREREG §6 dopisać stan dysku.

### LOW
**L1. Zapas pilota ~25–30%.** `waiter_bwide2x.py:14, 49–52`. Pilot mierzy pierwszą komórkę Llamy: 520 s/jedn. (T3) × 132–144 jednostki = 19–21 h
wobec progu 27 h; fałszywy PILOT_OVER, gdy pierwsza komórka trwa > 67–74 min. Realny czas całości z logów ≈ 12–16 h (limit 18 h trzyma).
Poprawka opcjonalna: `PILOT = 12` (dwie komórki) albo zostawić i zapisać ryzyko w PREREG §6. Szacunek „Gemma 15–45 min” jest za niski dla
gemma-2 poniżej L22 i gemma-3-1b poniżej L17 (w B-WIDE 49–111 min).

**L2. Kolejność biegu inna niż w PREREG.** `bwide2.py:189–198` vs `PREREG.md:66`. Komórki domykające lecą razem ze świeżymi komórkami Llamy
(jedno ładowanie modelu, warstwy rosnąco: 9, 10, 11, …), nie „na końcu”. Bez wpływu na wynik. Poprawka: poprawić zdanie w §6.

**L3. `tc_path` dla gemma-2 po przerwanym pobraniu.** `bwide2.py:45–50` — gdy katalog `layer_L/width_16k` istnieje bez pliku, każde wznowienie
kończy się `RuntimeError`. Poprawka: warunek pobrania `not list(loc.glob('average_l0_*/params.npz'))`.

**L4. `--adapter-test` nie zwraca kodu błędu przy `ok = False`.** `bwide2.py:316`. Czekacz czyta `adapter_test.json`, więc faza 0 działa,
ale uruchomienie ręczne kończy się rc = 0. Poprawka: `if not r['ok']: raise SystemExit(1)` (jak w `tier3.py:267`).

**L5. Stary `adapter_test.json` z `ok = true` pomija fazę 0.** `waiter_bwide2x.py:40`. Poprawka: zapisywać w JSON skrót `bwide2.py` albo commit
i porównywać w czekaczu; minimum — usunąć plik przy zamrożeniu.

**L6. `KOLEJKA_WPIECIE.md` pomija `HEAVY` i `NO_SKIP`.** Wpis `bwide3` ma oba (`queue_chain.py:368–369`). Poprawka: dopisać
`HEAVY += ('analysis/B_wide2_20261125/bwide2.py',)` i decyzję o `NO_SKIP`.

**L7. Bramki bez oznaczenia twarda/doradcza.** `PREREG.md` §3–§4. Poprawka: jedna linia — twarde: adapter-test, G1–G4, G2/G3-FIT, kryterium testu
domykającego, klasy Wilsona; doradcze: CI klastrowe, pilot czasu (proceduralny), prognozy.

**L8. Drobne.** Komentarz „PREREG §5” w `bwide2.py:203` → §4. `result_cells.json` zawiera sekcję `prognozy` ze starego B-WIDE (zamrożone
`BW.analyze` czyta `B_wide_20261121/PROGNOZY.json`; same `None`) — pominąć w raporcie. `analysis/B_lomo_20261125/` jest poza gitem, a jest
źródłem `TRANSFER_RULE` — dodać do commita zamrożenia razem z `SELEKCJA.json`/`units*/` po biegu (uwaga 5 z recenzji BT3). Czekacz nie sprawdza
STOP w trakcie `--run` (jak szablon `bwide3`).

## Czego nie dało się sprawdzić
`--adapter-test` (Llama L13, Site3R) nie był uruchomiony — wymaga forwardu modelu. Kod Site3R jest sprawdzony statycznie i na syntetyku;
pierwsze uruchomienie na prawdziwym modelu to twarda faza 0 czekacza już po zamrożeniu. Jeśli się nie powiedzie, poprawka będzie wymagała aneksu.

## Werdykt
Kod i PREREG są spójne, liczby z PREREG §1 odtworzone, ścieżki HF istnieją, analiza przechodzi na sucho. Żadne znalezisko nie blokuje biegu.
M1–M6 to poprawki małe (kilka linii kodu i tekstu), ale M1–M5 zmieniają treść zamrażanych plików, więc trzeba je wprowadzić albo jawnie odrzucić
przed tagiem — po zamrożeniu wymagałyby aneksu.

STATUS: POPRAWKI

## Dyspozycja autora (25.11)
POPRAWIONE: M1 (ZSET = z dawcy z collect), M2 i M3 (PREREG), M5 (etykieta WSPARTE (małe n)), M6 (kontrola dysku ≥10 GB), L1 (czas 19–21 h, limit 22 h), L2 (PREREG zgodny z kodem), L4, L5, L6, L7.
NIEZMIENIONE/UJAWNIONE: M4 (margines H-UT z CI — opisowo w raporcie wyniku), L3, L8.

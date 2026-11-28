# B-WIDE — reguła wyboru predyktora wg siły ingerencji, macierz komórek (PROJEKT PREREG, 21.11.2026)

**Status: zatwierdzony przez C 21.11; zamrożenie = commit + tag `freeze/B_wide/20261121` (FROZEN.json).** Etykieta: `TEST`. Decyzja C 21.11: B „do maksimum tego, co lokalnie” (16 GB RAM, CPU).

## 1. Teza testowana (z B v20)
Reguła R: wybór predyktora zmiany wyjścia MLP dla atrybucji zależy od siły ingerencji c: przy pełnej dawce (c=1) transkoder (TC)
przewiduje zmianę odczytu lepiej niż Taylor (JVP) i niż „bez zmiany” (zero); przy małej dawce (c=0,05) kolejność się odwraca
(Taylor < TC; TC może być gorszy od zera). Dotąd: gemma-3-270m L15 zaimek (B0, EXT-B-AFF, B-NULL-K512), gemma-3-1b L22 (tylko odwrócenie).
B-WIDE pyta: **w ilu komórkach (model × warstwa × odczyt) R zachodzi** — nie czy zachodzi „w ogóle”.

## 2. Inwentarz transkoderów (sprawdzone 21.11 przez API HF, tylko metadane; wszystkie darmowe, niegated)
| repo | model | warstwy | warianty | rozmiar params/warstwa (16k) | na dysku |
|---|---|---|---|---|---|
| google/gemma-scope-2-270m-pt | gemma-3-270m | 0–17 | 16k/65k/262k × l0 small/medium/big × (affine) | 84 MB | L15 medium, small_affine, medium_affine |
| google/gemma-scope-2-1b-pt | gemma-3-1b-pt | 0–25 | jw. | 151 MB | L13, L22 (small/medium/big/medium_affine) |
| google/gemma-scope-2-4b-pt | gemma-3-4b-pt | 0–33 | jw. | 336 MB | nie; model 4B też nie (bf16 ~8 GB, fp32 JVP nie mieści się obok kolejki) |
| google/gemma-scope-2b-pt-transcoders | gemma-2-2b | 0–25 | 16k, kilka l0 | ~302 MB | L13 (l0=48), L22 (l0=68) |
| mntss/transcoder-Llama-3.2-1B | Llama-3.2-1B (na dysku) | 0–15 | format circuit-tracer (features/*.bin) | do sprawdzenia (~GB/warstwę wg EXT-B) | nie |
| mwhanna/qwen3-0.6b-transcoders-lowl0, qwen3-1.7b-…-lowl0, qwen3-4b-transcoders | Qwen3 0.6B/1.7B/4B | wszystkie | circuit-tracer | do sprawdzenia | nie (Qwen3-1.7B-Base na dysku ≠ model treningu?) |
Gemma Scope 2 dla 12B/27B istnieje, ale model nie zmieści się lokalnie (CPU, 16 GB). Llama/Qwen wymagają nowego adaptera `Site`
(brak post-FFN norm; inny format transkodera) → **później**, nie listopad.

## 3. Macierz
- **Odczyty** (gotowe baterie): `pronoun` (she−he, bloki imion B0, `ext_B_20261119/run.py` name_blocks/records);
  `sva` (rzeczowniki atlas.tasks v3; szablony „The {s} that the {a} can see”, „The {s} near the {a}”; dawca = podmiot w liczbie przeciwnej,
  atraktor przeciwny do podmiotu; odczyt is−are; blok = rzeczownik podmiotu, 2 różne atraktory × 2 szablony × 2 kierunki; atraktory tylko
  z rzeczowników tej samej części FIT/TEST — rozłączność leksykalna obejmuje atraktory; dawca różni się też liczbą atraktora, więc w szablonie
  „near” ostatni token odbiorcy ≠ dawcy w połowie rekordów);
  `capital` (atlas.tasks CAPITALS+V3, kraje 1/3 FIT : 2/3 TEST; blok = para krajów; „The capital (city) of {c} is”; dawca = drugi kraj;
  odczyt logit(stolica A)−logit(stolica B); pary zbalansowane: każdy kraj w ≤ ⌈2N/K⌉ parach); `ioi` (imiona atlas.tasks, rozłączne pary; 4 szablony; dawca = zamienione powtórzone imię,
  odczyt logit(A)−logit(B)). Później `cmp_num`. Rekord ma `exp` (znak poprawnej odpowiedzi odbiorcy, dla G2). Każdy odczyt: 128 FIT /
  256 TEST rekordów, FIT/TEST rozłączne po jednostkach leksykalnych, SEED 20261121, tokeny odczytu jednotokenowe w danym tokenizerze
  (filtr przed losowaniem — zbiory bloków mogą różnić się między gemma-2 a gemma-3). Kod: run.py `task_records`.
  Ograniczenie: w `capital` kraje powtarzają się między blokami-parami (≤ 5 par/kraj w TEST; bootstrap blokowy po parach jest przybliżony,
  CI mogą być za wąskie).
- **Miejsca (model, warstwa)** — listopad, wszystko z dysku, bez pobierania: gemma-3-270m L15; gemma-3-1b L13, L22; gemma-2-2b L13, L22.
  Później: 270m L3/6/9/12, 1b L4/8/18, 2b L5/9/18 (pobranie ~84–302 MB/warstwę), Llama-3.2-1B, Qwen3-0.6B/1.7B.
- **Dawki:** c ∈ {0,05; 0,1; 0,25; 0,5; 1; 2} (jak EXT-B). Operator pełny z_c = z + c(z_dawcy − z) na wejściu MLP, ostatni token.
- **Predyktory i nulle (te same co B):** natywny, Taylor (JVP), TC (główny: 16k l0_medium bez skipu; opisowo affine), ridge (FIT, per
  szablon × dawka, λ=0,01), zero; null perm (błędy TC innych rekordów tej samej grupy, K=32, c∈{0,05;1}) — rozstrzygający dla orientacji;
  iso/cov/n4 tylko opisowo na komórce 270m L15 (B-NULL-K512 już to zrobił).

**Komórki: listopad 5 miejsc × 4 odczyty = 20 komórek (120 punktów dawki); później 10 miejsc × 5 odczytów = 50 (300).**

## 4. Bramki wejścia komórki (twarde; komórka nieprzechodząca = `NIETESTOWALNA`, raportowana, poza n)
G1 FVU transkodera na zwykłym tekście ≤ 0,50 (zamrożony próg EXT-B run.py, ANEKS_FVU_TEKST_v2; konwencja min-FVU). G2 trafność natywna odczytu (znak base zgodny z klasą)
≥ 0,80. G3 natywna zmiana odczytu przy c=1: mediana |Δy| ≥ 0,5 logita (inaczej brak sygnału do porównań). G4 równoważność wstawienia
≤ 2e-3 (odrzucenie przy > 2e-3) na 32 rekordach TEST komórki (jak pilot EXT-B; gradient odczytu nie jest tu używany, więc bez grad_rel_err).
G2/G3 selekcjonują komórki z dużą odpowiedzią — komórka odrzucona przez G3 to „brak mocy”, nie przegrana (raportowana z powodem).

## 5. Hipotezy i kryteria (z góry; po uwagach Astry 21.11, §11)
Metryka rel_rms(predyktor) względem natywnej zmiany odczytu; kontrasty SPAROWANE w obrębie rekordów, bootstrap blokowy B=4999, CI 95%.
Trzy kryteria na komórce, każde z klasą `TAK` (wszystkie CI hi < 0) / `PRZEGRANA` (któryś kontrast z CI lo > 0, czyli precyzyjnie
stwierdzone przeciwieństwo) / `BRAK_MOCY` (pozostałe):
- **R — zmiana rankingu** (twarde): c=1: TC < Taylor i TC < zero; c=0,05: Taylor < TC.
- **P — TC najlepszy przy pełnej dawce** (twarde): c=1: TC < Taylor, TC < zero **i TC < ridge**. (Komórka może mieć R=TAK przy P≠TAK —
  wtedy praktycznie wygrywa ridge; to jest osobny, jawny wynik.)
- **U — użyteczność reguły wyboru wg dawki** (twarde): dla każdej dawki metoda o najmniejszym rel_rms na **FIT** (Taylor, TC, ridge
  z cross-fitem 2-krotnym po jednostkach leksykalnych FIT — rekordy mieszające foldy nie wchodzą do oceny wyboru: sva 56, capital 48,
  pronoun/ioi 128 ze 128 rekordów; wszystkie metody oceniane na tym samym podzbiorze; zero) — wybór zamrożony przed TEST; na **TEST** średni po 6 dawkach rel_rms reguły minus średni
  rel_rms stałych reguł „zawsze TC”, „zawsze Taylor”, „zawsze ridge” — wszystkie CI hi < 0. Gdy wybór na FIT jest ten sam dla wszystkich
  dawek, U = `REGUŁA_STAŁA` (nie TAK, nie PRZEGRANA; raportowane osobno). Komórka bez kompletu 6 dawek = NIETESTOWALNA.
  Wybór na FIT i G1 zapisywane atomowo (fit/<komórka>.json) przed pomiarem TEST tej komórki.
- **Werdykt zbiorczy dla każdego kryterium osobno**, raport zawsze w obu mianownikach: k/N (zaplanowane) i k/n (testowalne), plus liczba
  PRZEGRANA, BRAK_MOCY, REGUŁA_STAŁA (U), NIETESTOWALNA (z powodem każdej) i NIEPOLICZONA (np. Tier 2 jeszcze nie biegł). `WSPARTE` jeśli k ≥ ⌈0,6 n⌉ **i** TAK w ≥ 2 rodzinach (gemma-3, gemma-2) **i**
  w ≥ 2 odczytach poza zaimkiem; `OBALONE (jako reguła ogólna)` tylko gdy k ≤ ⌊0,25 n⌋ **i** PRZEGRANA w ≥ ⌈0,5 n⌉ komórek (brak
  istotności nie jest obaleniem); inaczej `NIEROZSTRZYGNIĘTE`. n < 12 → `NIEROZSTRZYGNIĘTE`. Werdykt po Tier 1 (jedna rodzina →
  najwyżej NIEROZSTRZYGNIĘTE/OBALONE) i po Tier 1+2 (główny). Progi 60%/25% dotyczą tej macierzy (warstwy i odczyty dzielą modele —
  komórki nie są niezależne); werdykt opisuje macierz, nie populację artefaktów.
- Opisowo: TC vs zero przy 0,05, perm p-ranga przy c=1, wybory na FIT per dawka, dawka przecięcia.
- Komórka 270m L15 pronoun = replikacja na prawie nowych blokach (SEED 20261121; 5 ze 128 imion TEST było w TEST B0): liczona,
  werdykt raportowany także bez niej (N−1).

## 5a. Odczyt prospektywny (uwaga Astry d)
Prognozy per komórka (p_R, p_P, p_U, przewidywany wybór na FIT dla 0,05 i 1,0) zapisane w `PROGNOZY.json` i zamrożone w tym samym commicie
co PREREG, przed pomiarem. **`capital` = główny odczyt prospektywny**: żaden rekord capital nie był mierzony przed zamrożeniem
(sva/ioi częściowo widziane w smoke, §10). Wynik: Brier dla p_R/p_P/p_U (wszystkie komórki testowalne i osobno capital) i zgodność przewidzianych wyborów na FIT; komórki
  nietestowalne/niepoliczone wyłączone z Briera i liczone osobno (run.py `analyze`, pole `prognozy_ocena`).

## 6. Czas (licznik `feasibility.py` → `feasibility.json`; z ZMIERZONYCH pilotów EXT-B + odczyty FIT dla wyboru metody)
s/32 rekordy (collect, predict, readout/wariant): 270m 3,38/0,42/0,163 (pomiar); 2b 61,7/1,34/2,59 (pomiar); 1b 18,1/0,82/0,81 (interpolacja).
Listopad 20 komórek: **9,3 h** (5,3 h bez nulla perm); Tier 1 (1b + 270m) ≈ 2,4 h, Tier 2 (2b) ≈ 6,9 h. Później 50 komórek ≈ 18 h.
Limit preregu: Tier 1 ≤ 3 h, Tier 2 ≤ 8 h (bramka pilot_gate ×1,5). Smoke 270m (4 jedn. × 16 rek.): 78 s.

## 7. Pilot czasu (przed pełnym biegiem)
Tryb B pilot_gate (bieg zapisuje po każdej komórce×dawce, wznawia):
`python tools/pilot_gate.py --name B_wide_T1 --dir analysis/B_wide_20261121 (uruchamia `tools/waiter_bwide.py --tier 1`) `--limit-h 3 --units-total 72 --pilot-units 6 --probe "glob:analysis/B_wide_20261121/units_T1/*.json" -- python analysis/B_wide_20261121/run.py --run --tier 1`
(jednostka = komórka × dawka, plik units_T1/<klucz>.json zapisany atomowo; 12 komórek × 6). Kolejność Tier 1: gemma-3-1b L13, L22,
potem 270m — pilot (6 jednostek = pierwsza komórka 1b) mierzy najwolniejszy model, więc ETA jest zachowawcze. Tier 2 analogicznie `--limit-h 8 --units-total 48`, okno 23–07, wolne RAM ≥ 7,5 GiB (NIGHT_GIB). Pliki bramki osobno: `pilot_T1/`, `pilot_T2/`.
Jednostki NIETESTOWALNE zapisują się w sekundach i mogą zaniżyć s/jedn. pilota — zapas ×1,5 i kolejność (1b najpierw) to ograniczają.
Pilot uruchamia dopiero kolejka po T-e; nie w trakcie bieżących biegów.

## 8. Co do B v21 (listopad) a co później
- **Listopad, Tier 1 (≈2,4 h):** gemma-3-270m L15 + gemma-3-1b L13/L22 × 4 odczyty = 12 komórek. Daje „R w k z 12” w dwóch
  rozmiarach i 4 odczytach — to usuwa zarzut „jeden odczyt”. Wymaga tylko adaptera odczytów (sva/capital/ioi) + recenzji.
- **Listopad warunkowo, Tier 2 (≈6,9 h, noc, RAM ≥ 7,5 GiB):** gemma-2-2b L13/L22 × 4 = 8 komórek (druga rodzina). b_g2 z kolejki
  (EXT-B, 2b L22 zaimek, inne bloki i protokół) NIE jest reużywany: B-WIDE liczy komórkę od nowa; b_g2 zostaje osobnym wynikiem. Bez Tier 2 warunek „≥2 rodziny”
  nie jest spełnialny → v21 może powiedzieć tylko „w obrębie gemma-3”.
- **Później (grudzień):** przekrój warstw (pobranie), cmp_num, affine/65k jako oś wierności, Llama-3.2-1B i Qwen3 (nowy adapter),
  gemma-3-4b (RAM).

## 9. Ograniczenia
Jedna architektura rodziny Gemma w listopadzie; tylko ostatni token, tylko podwarstwa MLP; transkodery jednej szerokości; 1b czas
interpolowany; bloki odczytów z baterii atlasu, nie projektowane pod B; wielokrotne porównania przez werdykt k/n, nie korektę per komórka.

## 10. Ujawnienia przed zamrożeniem (21.11)
- Smoke (`run.py --smoke`, katalog tymczasowy): gemma-3-270m L15, odczyty sva i ioi, PIERWSZE 16 rekordów TEST, dawki 0,05 i 1,0 —
  liczby obejrzane przez autora (np. ioi 0,05: Taylor 0,04, TC 1,75; 1,0: Taylor 1,43, TC 1,25). Protokół nie był po tym zmieniany;
  te 16 rekordów zostaje w TEST (komórki 270m sva/ioi oznaczone w raporcie jako częściowo widziane). Czas smoke: 66 s na 4 jednostki × 16 rekordów.
- Selftest (`--selftest`, bez modelu): rekordy 128/256 dla 4 odczytów, rozłączność FIT/TEST, jednotokenowość, odczyt per rekord,
  atomowy zapis/wznowienie, werdykty k/n — PASS.

## 11. Dyspozycja uwag Astry (docs/audyty_2026-11-21/RECENZJA_ASTRA_B_2026-11-21.md, część B-WIDE)
- (a) Wybór metody ma uwzględniać ridge i zero — **PRZYJĘTE**: dodane twarde P (TC < ridge, zero, Taylor przy c=1) i U (reguła z FIT vs
  stałe reguły TC/Taylor/ridge na TEST); R zostaje jako osobny wynik „zmiana rankingu”.
- (b) Oba mianowniki, brak mocy ≠ przegrana — **PRZYJĘTE**: k/N i k/n, klasy TAK/PRZEGRANA/BRAK_MOCY/NIETESTOWALNA z powodem; OBALONE
  wymaga precyzyjnych przegranych. Zastrzeżenie o zależności komórek dopisane w §5.
- (c) Wybór metody na FIT, ocena na TEST — **PRZYJĘTE**: odczyty FIT dla wszystkich metod (ridge cross-fit po blokach, bez przecieku
  in-sample); koszt +~10% czasu (§6).
- (d) Prospektywny odczyt spoza zaimków — **PRZYJĘTE**: PROGNOZY.json zamrożone przed pomiarem; capital jako odczyt w pełni niewidziany.
  Częściowo: dla sva/ioi prognozy też są zamrożone, ale 16 rekordów TEST 270m było widziane w smoke — oznaczone.
- Bramka G3 selekcjonuje silne odpowiedzi — **CZĘŚCIOWO**: bramka zostaje (bez sygnału porównanie nie ma sensu), ale odrzucenia są
  raportowane jako brak mocy z medianą |Δy|, nigdy jako wynik negatywny/pozytywny.

## 12. Recenzja kodu przed zamrożeniem (Fable, `RECENZJA_KODU_FABLE.md`, werdykt PO_POPRAWKACH) — dyspozycja
- H1 duplikaty atraktorów sva — **PRZYJĘTE**: atraktory z puli tej samej części bez powtórzeń; selftest sprawdza brak duplikatów (text, donor).
- H2 przeciek FIT↔TEST przez atraktory — **PRZYJĘTE**: pole `lex` (podmiot + atraktor; para krajów; blok), selftest sprawdza rozłączność lex.
  Zestaw rekordów sva zmienił się po smoke z §10 (smoke był na starym zestawie; nowy smoke drukuje tylko liczby FIT).
- M1 wspólny katalog pilota — **PRZYJĘTE** (`pilot_T1/`, `pilot_T2/`). M2 reużycie b_g2 — **PRZYJĘTE** (§8 poprawiony: bez reużycia).
- M3 FIT bez zapisu/logu — **PRZYJĘTE CZĘŚCIOWO**: log etapów (FIT start, dawki, zapis, TEST collect, G4) i zapis wyboru na FIT + G1 do
  `fit/<komórka>.json` przed TEST; macierze ridge d×d nie są zapisywane (2b ≈ 1 GB/komórkę) — po wznowieniu przeliczane z FIT collect
  (bez kosztownych odczytów FIT); wybór metody zawsze ten zapisany.
- M4 rng nulla perm po wznowieniu — **PRZYJĘTE**: ziarno per jednostka (SEED + sha(klucz)).
- M5 capital: kraje w obu foldach, powtórzenia w TEST — **PRZYJĘTE**: cross-fit po jednostkach leksykalnych (mieszane rekordy poza oceną),
  pary zbalansowane (≤ ⌈2N/K⌉ na kraj); zależność par pozostaje ograniczeniem (§3).
- M6 Brier/zgodność — **PRZYJĘTE** (`prognozy_ocena`). M7 reguła stała / niekompletne dawki — **PRZYJĘTE** (`REGUŁA_STAŁA`, komplet 6 dawek).
- M8 w sva dawca różni się atraktorem — **PRZYJĘTE jako ujawnienie** (§3), bez zmiany projektu.
- LOW: L1 (`>` 2e-3), L2 (dokumentacja 7,5 GiB / „przed rr”), L3 (asercja 128/256), L4 (`niepoliczone` osobno), L7 (czekacz czeka na FROZEN.json
  zamiast trwałego FAIL), L10 (ujawnienie imion B0), L11 (gc.collect) — **PRZYJĘTE**; L5 (cross-fit na połowie FIT faworyzuje mniej ridge),
  L8 (szybkie jednostki nietestowalne w pilocie), L9 (dłuższe prompty ioi) — **UJAWNIONE**, bez zmiany (zapas ×1,5); L6 — bez zmiany
  (analyze już traktuje komórkę z jakąkolwiek jednostką nietestowalną jako NIETESTOWALNĄ).
- Re-recenzja Fable: GOTOWE_DO_ZAMROŻENIA. R1 (bloki sva w TEST dzielą atraktory, np. „editor” w 28/256 rekordów — bootstrap
  przybliżony jak w capital) i R2 (wybór na FIT z 56/48 rekordów w sva/capital) — UJAWNIONE. R3 (7,5 GiB) — poprawione. R5: atlas/tasks.py
  zamrożony w tym samym commicie (asercje liczby par capital są na styk).

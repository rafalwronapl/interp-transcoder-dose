# Recenzja kodu i prerejestracji B-WIDE przed zamrożeniem (Fable 5.2, 21.11.2026)

Recenzent: Claude Fable 5.2, świeży kontekst (autor: Opus 5.5). Przedmiot: `PREREG.md`, `run.py`, `feasibility.py`, `PROGNOZY.json`,
`tools/waiter_bwide.py`, diff `tools/queue_chain.py`; zamrożone `ext_B_20261119/run.py` + `extlib.py` + `cheap_tests_20261118/common.py`
czytane w całości (bez zmian w git status).

**Co faktycznie sprawdzono (nie z raportu):**
- uruchomione: `run.py --selftest` (PASS), `DRY=1 tools/queue_chain.py` (DRY OK, check_graph True), `DRY=1 waiter_bwide.py --tier 1/2`;
- własny skrypt (bez modelu, same tokenizery gemma-3-270m, gemma-3-1b-pt, gemma-2-2b): zbudowane rekordy FIT/TEST wszystkich 4 odczytów,
  policzone duplikaty, wspólne słowa FIT/TEST, foldy, grupy nulla, udział krajów, długości tokenów; wywołane `analyze`/`cell_verdict`
  na syntetyku (reguła stała, brak dawek), `null_draws` przy wznowieniu, progi ⌈0,6n⌉/⌊0,25n⌋ dla n=12…20, zgodność kluczy PROGNOZY,
  nagłówki 5 plików transkoderów.
- NIE sprawdzono liczbowo: ścieżka z modelem (collect/ys/equiv/choose_conv na prawdziwych aktywacjach) — tylko analiza kodu. Smoke autora
  nie był powtarzany (zakaz). W tej części recenzja ma status doradczy.

## Uwagi

### HIGH (poprawić przed zamrożeniem)

**H1. `sva`: zduplikowane rekordy (32 z 256 TEST, 8 ze 128 FIT).** `run.py:43` `pool=NS[nf+nt:]+NS` zawiera 11 rzeczowników dwukrotnie
(59 rzeczowników, 48 podmiotów); `run.py:46` bierze 2 pierwsze z posortowanej puli, więc dla części podmiotów oba „atraktory” to ten
sam wyraz. Przeliczone: 4 bloki TEST i 1 blok FIT mają tylko 4 unikalne teksty zamiast 8 (identyczne dla 3 tokenizerów). Skutki:
PREREG §3 („2 atraktory”) niespełniony; efektywne n mniejsze; w nullu perm rekord może dostać błąd swojego duplikatu (ta sama grupa
tpl|dir), czyli własny błąd — permutacja „bez punktów stałych” przestaje nią być. Selftest tego nie łapie (sprawdza tylko liczbę 128/256).
Poprawka: pula bez powtórzeń (`ordered(sorted(set(pool)),…)`), plus w selfteście `assert len({(r['text'],r['donor']) for r in R})==len(R)`
dla każdego odczytu.

**H2. `sva`: FIT i TEST nie są rozłączne leksykalnie — przeciek na korzyść ridge.** `run.py:43`: atraktory losowane z WSZYSTKICH
rzeczowników. Przeliczone: 12 podmiotów FIT występuje jako atraktory w TEST, 10 podmiotów TEST jako atraktory w FIT, 12 atraktorów
wspólnych; 54 wspólne słowa FIT/TEST (pronoun 0 imion, capital 0 krajów/stolic, ioi 0 imion). PREREG §3 obiecuje „FIT/TEST rozłączne po
jednostkach leksykalnych”. To nie jest kosmetyka: w szablonie `near` ostatni token (miejsce interwencji, wejście ridge x=c·d) TO JEST
atraktor, więc ridge uczony na FIT widzi w TEST te same wyrazy na pozycji interwencji → zaniżony błąd ridge w TEST → skrzywione P (TC<ridge)
i U w 5 komórkach sva. Selftest (`run.py:216-218`) sprawdza tylko `block` (podmiot). Poprawka: rozdzielić 11 rzeczowników spoza podmiotów
na pulę atraktorów FIT (np. 4) i TEST (7), albo atraktory brać z podmiotów tej samej części; selftest: rozłączność zbioru WSZYSTKICH
słów treści (tekst+dawca minus słowa szablonu) FIT vs TEST. Po zmianie zaktualizować §10 (16 rekordów sva widzianych w smoke zmieni
skład — ujawnić, że smoke był na starym zestawie).

### MEDIUM

**M1. Wspólny katalog bramki pilota dla obu tierów.** `waiter_bwide.py:34` `--dir analysis/B_wide_20261121` dla tier 1 i 2;
`pilot_gate.py` trzyma tam `PILOT_OVER`, `PILOT.json`, `pilot_gate.log`. PILOT_OVER z jednego tieru powoduje natychmiastowe rc=3 drugiego
(„PILOT_OVER istnieje -> nie startuję”) → `BWIDE<t>_FAIL` bez policzenia czegokolwiek; PILOT.json jest nadpisywany. Poprawka:
`--dir analysis/B_wide_20261121/pilot_T{t}` (sonda i ścieżki run.py bez zmian).

**M2. PREREG §8 ↔ kod: „b_g2 = komórka (2b, L22, pronoun) … reużyta, nie liczona ponownie”.** Kod (`run.py:21-22`, `276-279`) liczy tę
komórkę od nowa na blokach SEED 20261121 i niczego nie reużywa (i dobrze: b_g2 ma inne bloki 20261119, brak odczytów FIT i `fit_rel_rms`,
więc nie da się z niego policzyć U). Poprawka: usunąć zdanie z PREREG §8 (b_g2 = osobna replikacja EXT-B, B-WIDE liczy własną komórkę).

**M3. Etap FIT i zbieranie TEST bez logu i bez zapisu (warunek konieczny AGENTS.md, zapis C 19.11).** `run.py:115-130`: collect FIT,
6 dawek × 5 wariantów odczytu, collect TEST i G4 dzieją się przed pierwszą jednostką komórki, bez żadnej linii w logu; dla gemma-2-2b to
ok. 15–20 min ciszy na komórkę i całość jest powtarzana przy każdym wznowieniu. Dodatkowo PREREG §5 mówi „wybór zamrożony przed TEST”,
a `fit_rel_rms` trafia na dysk dopiero razem z jednostką TEST. Poprawka: po etapie FIT zapisać atomowo `fit_T<t>/<model>__L__<rd>.json`
(FITSEL, gate, rms) + ridge do npz i wczytywać przy wznowieniu; linie logu (bez zwiększania licznika jednostek): „FIT collect”, „FIT dawka
c i/6”, „TEST collect”, „G4 eq=…”.

**M4. Null perm nieodtwarzalny po wznowieniu.** `run.py:132` jeden `rng` na komórkę, zużywany kolejno przez dawki (`run.py:143`).
Sprawdzone: losowania dla dawki 1,0 po wznowieniu (0,05 już na dysku) różnią się od biegu ciągłego. Poprawka: rng per jednostka, np.
`np.random.default_rng([SEED, h(k) % 2**32])` wewnątrz pętli dawek.

**M5. `capital` (główny odczyt prospektywny): przeciek wewnątrz FIT i niezbalansowane bloki.** (a) `run.py:119` foldy po bloku-parze, ale
11 z 13 krajów FIT jest w obu foldach (foldy 24/40) → cross-fit ridge na FIT jest zawyżony względem TEST (nowe kraje) → wybór metody na FIT
skrzywiony ku ridge właśnie w capital → U trudniejsze z powodu artefaktu. (b) TEST: 64 pary z 26 krajów dobierane hashem — Cuba w 40/256
rekordów, Monaco 32, England 28; bootstrap po parach traktuje je jako niezależne → CI za wąskie (TAK i PRZEGRANA zbyt łatwe). PREREG §3
ujawnia (b) jako „przybliżony”, ale da się to tanio naprawić przed zamrożeniem: pary w układzie cyklicznym (każdy kraj w ~5 parach),
w FIT pary tylko wewnątrz dwóch połówek krajów (6+7 → 36 par ≥ 32) i fold = połówka; opcjonalnie analiza czułości z bootstrapem po krajach.

**M6. Trafność prognoz (PREREG §5a) nie jest zaimplementowana ani dookreślona.** `run.py:201-204` tylko zestawia prognozę z wynikiem;
Brier i „zgodność wyborów” nie są liczone, a PREREG nie mówi, co z komórkami NIETESTOWALNYMI (pominąć? wynik 0?). Po obejrzeniu wyników
to będzie wybór post hoc. Poprawka: dopisać do `analyze` Brier dla p_R/p_P/p_U po komórkach testowalnych (osobno capital), zgodność
`fit_choice` dla 0,05 i 1,0, i jedno zdanie w §5a o komórkach nietestowalnych.

**M7. Kryterium U przy regule stałej i przy brakujących dawkach.** (a) Gdy FIT wybierze tę samą metodę dla wszystkich dawek, kontrast
„reguła − zawsze ta metoda” jest tożsamościowo 0 (sprawdzone: CI [0;0]) → U nigdy TAK, klasa `BRAK_MOCY`, choć to nie jest brak mocy.
Dopisać w §5 wprost („reguła stała = U nie-TAK z definicji”) i raportować osobną etykietę/licznik `REGUŁA_STAŁA`. (b) `run.py:166,197`:
komórka z samymi dawkami 0,05 i 1,0 jest uznawana za testowalną, a U liczy się z 2 dawek (sprawdzone). Poprawka: wymagać kompletu
`set(DOSES)<=set(u)`, inaczej `NIEKOMPLETNA` (poza n, z powodem).

**M8. `sva`: dawca różni się też liczbą atraktora; w `near` ostatni token odbiorcy ≠ dawcy (128/256 rekordów).** Zgodne z PREREG §3
(„atraktor przeciwny do podmiotu”), więc to nie rozjazd, ale: Δz przy c=1 miesza zmianę liczby podmiotu ze zmianą tożsamości ostatniego
tokenu, a atraktor niezgodny u odbiorcy obniża trafność natywną (ryzyko odpadnięcia na G2). Wcześniejszy projekt labu (`extlib.donor_text`)
trzymał atraktor stały. Decyzja autora; minimum: zdanie w §9 i raport per szablon (`that` vs `near`).

### LOW

- L1. G4: PREREG „≤ 2e-3”, kod `run.py:130` odrzuca przy `eq>=2e-3` — ujednolicić (`>`).
- L2. PREREG §7 i docstring `waiter_bwide.py:3`: „≥ 7 GiB”, kod `NIGHT_GIB=7.5`; docstring `:2` „przed canary” (jest: przed rr); komenda
  w §7 ma wklejony nawias w środku.
- L3. `run.py:108-110`: brak asercji `len(Rf)==128 and len(Rt)==256` w biegu (dziś spełnione dla 3 tokenizerów — przeliczone; strażnik
  na przyszłe miejsca). Przy niedoborze: `untestable('za mało rekordów')`.
- L4. `verdict` (`run.py:185`): `nietestowalne=N−n` wrzuca do jednego licznika komórki niepoliczone (np. `--analyze` po samym Tier 1 z N=20
  → „19 nietestowalnych”). Rozdzielić `niepoliczone`.
- L5. Cross-fit ridge uczy się na połowie FIT (ioi: 14–18 wierszy na szablon, foldy 18/14), ridge TEST na całym FIT → wybór na FIT
  pesymistyczny dla ridge. Ujawnić w §9.
- L6. `unit_ok` (`run.py:91-94`) sprawdza tylko poprawność JSON; `untestable` po wznowieniu może dać komórkę mieszaną, którą `analyze`
  odrzuca w całości (`run.py:196`). Mało prawdopodobne; wystarczy log ostrzegawczy.
- L7. `waiter_bwide.py:26`: start przed FROZEN.json zapisuje trwały `BWIDE<t>_FAIL` (kolejka przepuszcza dalej, B-WIDE nie ruszy bez
  ręcznego usunięcia) — czekacze uruchamiać dopiero po zamrożeniu. STOP działa tylko przed startem biegu (docstring sugeruje więcej).
- L8. Jednostki NIETESTOWALNE zapisują się w sekundach i zaniżają s/jedn. pilota (pierwsza komórka odrzucona → PASS „za darmo”).
- L9. `feasibility.py`: czasy z zaimków (8–13 tokenów); ioi ma 15 tokenów, do tego G4 i etap FIT collect — zapas ×1,5 powinien wystarczyć.
- L10. Komórka-replikacja: 5 ze 128 imion TEST B-WIDE było w TEST B0 (2 imiona FIT też) — „nowe bloki” = prawie nowe; jedno zdanie w §5.
- L11. `run.py:280` `del S,P,site` bez `gc.collect()` (cykle haków) — przy 1b L13→L22 chwilowo dwa strumienie.

## Sprawdzone i poprawne

- Podmiana `XB.readout`: `collect` i `ys` szukają `readout` w globalach modułu XB, więc `set_readout` działa; wiersze `Hh[i]` = rekordy
  w kolejności R (asercja n==len(R)); w `equiv_check` odczyt, cache, ampid, z, d, base cięte spójnie do 32 i odczyt przywracany.
- Znaki: `exp` zgodny z klasą odbiorcy we wszystkich 4 odczytach; dawca zawsze z klasy przeciwnej; Y = odczyt po wstawce − base.
- FIT→TEST: ridge per szablon×dawka uczony tylko na FIT (rms z FIT), wybór metody z `fit_rel_rms`, konwencja TC z tekstu; G1 = zamrożone
  `choose_conv` z progiem 0,50 (SystemExit → NIETESTOWALNA). Rozłączność FIT/TEST: pronoun, capital, ioi — OK.
- Null perm: grupy tpl|dir, K=32, dawki 0,05 i 1 (poza H1/M4).
- Werdykt: klasy TAK/PRZEGRANA/BRAK_MOCY, R/P/U, k/n i k/N, n<12, ≥2 rodziny, ≥2 odczyty poza zaimkiem, OBALONE — zgodne z PREREG §5;
  progi zmiennoprzecinkowe poprawne dla n=12…20; wariant bez replikacji (N−1).
- Zapis atomowy (mkstemp+replace, .tmp poza sondą glob), wznowienie po jednostce, log i/N, %, ETA od jednostek bieżącego biegu.
- Kolejka: `bwide1` po `b_g2`, przed `rr`, w NO_SKIP, 5 GiB; `bwide2` nocny, 7,5 GiB, brak ciężkich; DONE tylko rc=0 + result_T<t>.json
  (`finish.py`), STOP/PILOT_OVER/wyjątek → FAIL; `run.py` i `pilot_gate.py` w HEAVY; PROGNOZY 20/20 kluczy; 5 plików transkoderów na dysku.

## Werdykt: PO_POPRAWKACH

Konieczne przed zamrożeniem: H1, H2 (zmieniają zestaw rekordów sva, więc muszą wejść przed commitem/tagiem) oraz M1–M4. M5–M7 zalecane
przed zamrożeniem, bo po pierwszym wyniku byłyby już aneksem. Po poprawkach: ponowny selftest z nowymi asercjami i krótkie sprawdzenie
H1/H2/M1–M4 przez tego samego recenzenta.

---

## Re-recenzja po poprawkach (Fable 5.2, 21.11.2026, ten sam recenzent)

Przedmiot: zmienione `run.py`, `PREREG.md` (§3, §5, §5a, §7, §8, §12), `tools/waiter_bwide.py`. Zamrożone pliki EXT-B nadal bez zmian.
Uruchomione ponownie: `run.py --selftest` (PASS, z nowymi asercjami), `DRY=1 queue_chain.py` (DRY OK), `DRY=1 waiter_bwide.py --tier 1`,
własny skrypt na 3 tokenizerach oraz `fit_stage` na podstawionych `XB.predictions`/`XB.ys` (bez modelu) i `analyze` na syntetyku.
Ścieżka z modelem nadal nieprzeliczana przeze mnie (smoke z wznowieniem zgłasza autor) — w tej części status doradczy.

**Zamknięte (przeliczone):**
- H1: duplikaty (text, donor) = 0 w FIT i TEST dla wszystkich 4 odczytów × 3 tokenizery; selftest ma asercję.
- H2: wspólne słowa treści FIT/TEST w sva = 0 (było 54); pronoun 0, ioi 0, capital tylko „Ireland” (Ireland vs Northern Ireland, różne
  stolice). Selftest sprawdza rozłączność `lex` łącznie z atraktorami.
- M1: `--dir pilot_T{t}` osobno. M2: §8 bez reużycia b_g2. M4: ziarno per jednostka, powtarzalne. L1, L3, L4, L7, L11: w kodzie.
- M3: log etapów (`PR.note`) i `fit/<komórka>.json` (wybór na FIT + G1) zapisane atomowo przed collect TEST; katalog `fit/` nie wpada
  do sondy `units_T<t>/*.json` ani do `analyze` (glob nierekurencyjny). Brak zapisu macierzy ridge — uzasadnione rozmiarem, akceptuję.
- M5: cross-fit po jednostkach leksykalnych — przeciek trening/test w foldach = 0 jednostek; rekordy mieszane poza oceną, wszystkie metody
  oceniane na tym samym podzbiorze. Pary capital: max 20 rekordów na kraj w TEST (było 40), asercja `len(pairs)==need` przechodzi dla
  3 tokenizerów.
- M6: `prognozy_ocena` liczy Brier (ogółem i capital) i zgodność wyborów; M7: `REGULA_STALA` (kontrast tożsamościowy pominięty), komórka bez
  kompletu 6 dawek = nietestowalna z powodem; `niepoliczone` osobno — sprawdzone na syntetyku. M8: ujawnione w §3.

**Nowych błędów nie znalazłem.** Uwagi pozostałe, wszystkie LOW (nie blokują zamrożenia; można dopisać jednym zdaniem przed commitem):
- R1. Po zmianie H2 atraktory sva to inne podmioty tej samej części, więc bloki TEST dzielą słowa (np. „editor” w 28/256 rekordów) —
  bootstrap po podmiocie jest przybliżony tak jak w capital; §3 mówi to tylko o capital.
- R2. Ocena wyboru na FIT po zmianie M5 opiera się na mniejszych próbach: sva 56/128 rekordów (ridge uczony na 14 wierszach na szablon),
  capital 48/128 (10–14 wierszy). Wybór jest przez to bardziej zaszumiony i pesymistyczny dla ridge (rozszerzenie L5) — ujawnić liczby w §9.
- R3. PREREG §8 nadal „RAM ≥ 7 GiB” (§7 i kod: 7,5).
- R4. Selftest nie obejmuje `fit_stage`, `REGULA_STALA`, `prognozy_ocena` ani wczytania `fit/*.json` (sprawdziłem je własnym skryptem
  i czytaniem kodu; wznowienie z plikiem fit pokrywa smoke autora).
- R5. Wyczerpana pula zapasowa: asercje `len(pairs)==need` (capital: 32 pary przy limicie 32,5; 64 przy 65) i 128/256 są na styk —
  dziś przechodzą, ale każda zmiana list w `atlas.tasks` po zamrożeniu wywróci bieg (rc≠0 → FAIL). `atlas/tasks.py` powinien być
  w commicie zamrożenia.

## Werdykt re-recenzji: GOTOWE_DO_ZAMROŻENIA

# Recenzja kodu i aneksu B-WIDE Tier 3 przed zamrożeniem (Fable 5.2, 23.11.2026)

Recenzent: Claude Fable 5.2, świeży kontekst. Przedmiot: `tier3.py`, `ANEKS_TIER3_20261123.md`, `tools/waiter_bwide3.py`,
`KOLEJKA_TIER3.md`, `adapter_test_T3.json`. Kontekst zamrożony czytany w całości: `PREREG.md`, `run.py`, `ext_B_20261119/run.py`,
`ext_B_20261119/extlib.py`, `cheap_tests_20261118/common.py`, `tools/waiter_bwide.py`, `tools/finish.py`, `tools/pilot_gate.py`,
fragmenty `tools/queue_chain.py` i `tools/waiter_guard.py`. Niczego nie edytowałem poza tym plikiem.

**Co faktycznie sprawdzono (nie z raportu):**
- `tier3.py --selftest` — PASS.
- Własny skrypt bez modelu: import `tier3.py` (`XB` = `ext_B_20261119/run.py`, `XB.collect is collect3` — podmiana działa);
  tokenizery Llama-3.2-1B i Qwen3-0.6B: wszystkie 4 odczyty dają 128 FIT / 256 TEST, tokeny odczytu jednotokenowe (asercje
  `task_records`/`run_cell` nie wybuchną); wywołanie zamrożonego `BW.equiv_check` na sztucznym `Site3` w trybie `resid`;
  liczbowo `norm(to_resid(z_c))` wobec `z_c` dla dawek 0–2.
- Nagłówki plików transkoderów (kształty, dtype) i wagi `post_attention_layernorm` dla wszystkich 8 warstw-kandydatów.
- Przeliczenie T1+T2 z surowych jednostek (`units_T1`, `units_T2`, zamrożone `analyze`, B=4999): 6 testowalnych z 20, R 6/6, P 4/6,
  U 6/6, 14 odrzuceń = 14× G3 — zgodne z aneksem §1. Tabela aneksu §3 zgodna z `adapter_test_T3.json`.
- NIE sprawdzono liczbowo: ścieżki z modelem (collect/ys/choose_conv na prawdziwych aktywacjach — zakaz uruchamiania modeli) ani
  `DRY=1` czekacza (wpisu `bwide3` w kolejce nie ma, a `ready_key` ma skutki uboczne — patrz M2). W tej części recenzja jest doradcza.

## HIGH (poprawić przed zamrożeniem)

**H1. Llama: każda komórka wywróci się na G4 (`RuntimeError`), cały Tier 3 skończy się FAIL.**
`run.py:102–103` (`equiv_check`) woła `XB.predictions(site,Cs,1.0)` na 32 pierwszych rekordach TEST, a `predictions` liczy też
`site.tc(...)`. W trybie `resid` `tier3.py:65` (`to_resid`) wymaga `len(rows_s)==z.shape[0]`; po `collect` na TEST `rows_s` ma 256
wierszy, a `z` 32. Odtworzone na sztucznym `Site3`: `RuntimeError: Site3 resid: brak/zla skala wierszy (256 vs 32)`.
Adapter-test tego nie złapał, bo n=8 ≤ 32 (podzbiór = całość). Skutek: po pełnym etapie FIT pierwszej komórki Llama (biegnie pierwsza)
`--run` kończy się rc≠0 → `BWIDE3_FAIL`, Qwen nie rusza. Qwen (tryb `in`) nie jest dotknięty.
Poprawka (bez ruszania `run.py`): w `tier3.py` obudować zamrożone `BW.equiv_check` tak jak `collect`:
`_eq0=BW.equiv_check; def equiv_check3(P,site,C,R): full=getattr(site,'rows_s',None); if full is None: return _eq0(P,site,C,R);
site.rows_s=full[:min(32,len(R))]; try: return _eq0(P,site,C,R); finally: site.rows_s=full; BW.equiv_check=equiv_check3`
(`run_cell` szuka `equiv_check` w globalach modułu `BW`, więc podmiana zadziała). Dodać test: patrz M4.

**H2. Tryb `resid`: `norm(r_c) = z_c` jest prawdą tylko dla c ∈ {0, 1}; transkoder Llama nie widzi składowej radialnej ingerencji.**
`tier3.py:8–9` (docstring: „norm(r_c) = z_c z dokładnością eps”) i `ANEKS §3` („przeciwobraz z_c”) — to nieprawda dla c ∉ {0,1}.
`z_c = z + c(z_d − z)` leży poza obrazem RMSNorm: rms(z_c/gain)² = 1 − 2c(1−c)(1−cos(u,u_d)) ≠ 1, więc przeciwobraz nie istnieje;
`to_resid` (`tier3.py:66`) renormalizuje, czyli `norm(r_c) = z_c / rms(u_c)`. Natywne `f` i Taylor dostają pełne `z_c`, a TC punkt
odpowiadający `z_c/rms(u_c)`. Przeliczone na syntetyku: ‖norm(r_c) − z_c‖ / ‖c·d‖ = 0,24 (c=0,05), 0,13 (c=0,5), 0,23 (c=2) przy
cos 0,9 oraz 0,51 / 0,28 / 0,37 przy cos 0,5; 0 dla c=0 i c=1. To efekt pierwszego rzędu w c (część c·d wzdłuż z).
Skutek dla wniosków: w komórkach Llama TC jest konstrukcyjnie upośledzony przy małych/pośrednich dawkach i przy c=2, a dokładny przy
c=1 — czyli adapter sam wzmacnia wzór „Taylor < TC przy 0,05, TC wygrywa przy 1” (noga małej dawki kryterium R, wybór na FIT i U).
W Gemmie i Qwen TC dostaje `z_c` wprost, więc komórki Llama nie są porównywalne w tej osi. Test `norm_roundtrip` sprawdza tylko c=0.
Poprawka minimalna (bez zmiany operatora): (a) poprawić docstring i §3 („dokładne dla c=0 i c=1; dla pozostałych dawek TC dostaje
kierunek z_c w skali residualu odbiorcy, składowa radialna jest pominięta”); (b) dopisać to w §8 jako ograniczenie z kierunkiem
stronniczości; (c) zapisać diagnostykę z FIT do `gate` (np. `collect3` liczy medianę cos(u,u_d) i rms(u_c) per dawka do `site.diag`,
`choose_conv` dokleja ją do zwracanego słownika — trafia do jednostek bez zmiany `run_cell`); (d) zapowiedzieć z góry werdykt
rozszerzony także bez komórek Llama. Zalecane dodatkowo (opisowo, z góry nazwane): wariant czułości `r_c' = s·u_c` (bez
renormalizacji, TC widzi całą ingerencję) na dawkach 0,05 i 1.

**H3. Wyciek pamięci: transkodery kolejnych warstw tego samego modelu nie są zwalniane.**
`tier3.py:54` rejestruje `s._capture` (metoda związana) na `lay.post_attention_layernorm` i nigdy nie zdejmuje haka; `tier3.py:200`
(`del site;gc.collect()`) niczego nie zwalnia, bo hak w module modelu trzyma `site`, a z nim `site.T`. W `do_run` (`tier3.py:196–200`)
przy k różnych L\* dla Llama w RAM zostaje k × ≈2,2 GB (do 4 → ≈8,8 GB) plus chwilowo +1,1 GB przy `.T.contiguous()` (`tier3.py:30`).
Aneks §6 i próg kolejki 6 GiB zakładają jeden transkoder (2,2 GB). Wybór per odczyt czyni ≥ 2 różne warstwy prawdopodobnymi → swap
(zamulenie maszyny, zawyżony czas → PILOT_OVER) albo `MemoryError` → FAIL.
Poprawka: zachować uchwyt (`s._hk=...register_forward_hook(...)`), dodać `def close(s): s._hk.remove(); s.T=None; s.mlp=None`, wołać
`site.close()` przed `del site` w `do_run` (i dla `sites` w `select_model`, tam nieszkodliwe).

## MEDIUM

**M1. Aneks §1/§5: zmiana „werdyktu głównego” po obejrzeniu T1+T2 i nieujawniona arytmetyka rozszerzenia.**
PREREG §5 nazywa głównym werdykt T1+T2; aneks §5 ogłasza głównym T1+T2+T3 — po tym, jak znane jest R 6/6, U 6/6, P 4/6.
Funkcja `verdict` rzeczywiście się nie zmienia, ale skutki trzeba napisać wprost: (i) dla R i U warunki „≥ 2 rodziny” i „≥ 2 odczyty
poza zaimkiem” są JUŻ spełnione w T1+T2 (gemma-2 ma 3 komórki TAK dla R, nie jedną — zdanie z §1 jest prawdziwe tylko dla P);
blokuje wyłącznie n < 12; (ii) n ≥ 12 wymaga ≥ 6 testowalnych z 8 nowych (ioi było nietestowalne w 5/5 miejsc T1/T2), więc
NIEROZSTRZYGNIĘTE przez n pozostaje realne; (iii) przy n = 12/13/14 do WSPARTE dla R wystarczą 2/2/3 nowe TAK (25–38% nowych komórek);
dla P potrzeba 4/4/5; (iv) OBALONE jest nieosiągalne (k ≥ 6 > ⌊0,25·14⌋). Proponowany zapis: werdykt prerejestrowany główny = T1+T2
(NIEROZSTRZYGNIĘTE, zostaje); T1+T2+T3 = „werdykt rozszerzony (aneks po wyniku T1+T2)”; z góry: raport k/n osobno dla T3, a gdy
łączny wyjdzie WSPARTE przy k_T3/n_T3 < 0,6 — tekst mówi „WSPARTE w macierzy łącznej, niepotwierdzone w nowych rodzinach”; etykieta
„WSPARTE (małe n)” (AGENTS, n < 30).

**M2. Czekacz i instrukcja kolejki nie korzystają z infrastruktury z 23.11.**
`waiter_bwide3.py:25,35`: jednorazowy `import queue_chain` + `Q.ready_key` zamiast `Q.check(KEY)` (przeładowanie modułu — naprawa
zakleszczenia „stary moduł w żywym czekaczu”); czekacz długo czeka na `FROZEN_T3.json`, a kolejka jest w tym czasie edytowana, więc
użyje starych ORDER/PREV. `waiter_bwide3.py:26–27`: brak wpisu sprawdzany tylko raz na starcie → natychmiastowy trwały `BWIDE3_FAIL`,
który kolejka potem potraktuje jako „krok przepuszczony”. `waiter_bwide3.py:52`: brak `waiter_guard.guard(KEY, main)` (rejestr
`tools/.queue_live`, zdejmowanie HELD, FAIL przy każdym wyjściu) — `waiter_bwide.py:50` już go ma. `waiter_bwide3.py:20`: `Q.PY`
zamiast `sys.executable`. `waiter_bwide3.py:23`: DRY woła `Q.ready_key` → `run_posts()` (może uruchomić posty i pisać logi przeskoku) —
„bez skutków” dotyczy tylko plików DONE/FAIL; wypisać samo `GIB/ORDER/PREV` albo opisać uczciwie.
`KOLEJKA_TIER3.md:6–13`: brakuje wpisów `WAITER['bwide3']` (`check_graph` ma asercję `set(ORDER+NIGHT) <= set(WAITER)`) i
`STOP_FILES['bwide3'] = ['B_wide_20261121/STOP_BWIDE3']`; `KOLEJKA_TIER3.md:23`: przy wznowieniu trzeba najpierw usunąć/zarchiwizować
`BWIDE3_FAIL` i ewentualny `pilot_T3/PILOT_OVER` (inaczej następnik ruszy równolegle, a `pilot_gate` zwróci 3 od razu).

**M3. Tożsamość modelu i transkoderów słabo związana.**
`tier3.py:136–137`: `hf_hub_download` bez `revision=` — pliki pobrane przed zamrożeniem (Llama L13, Qwen L22) i pobierane w `--select`
mogą pochodzić z różnych stanów repo; brak zapisu sha256 pobranych plików. `tier3.py:21`: Llama nie ma asercji tożsamości (Qwen ma
rozmiar). Poprawka: przypiąć commit repo w `FAM3` (`revision=`), logować sha256 każdego użytego pliku TC do `log_T3.txt`/`gate`,
dodać `model_bytes=2471645608` dla Llama (jest `DOWNLOAD_PROVENANCE.json`: meta-llama/Llama-3.2-1B, rev. 4e20de36…).

**M4. Testy nie przechodzą ścieżki prawdziwego biegu.**
`tier3.py:211–226` (`adapter_test`) działa na n=8 i tylko c=0 dla round-tripu; nie odtwarza sekwencji `run_cell`
(collect zbioru A → `choose_conv` → `predictions` wszystkich dawek → collect zbioru B → `equiv_check` na 32 → `predictions`).
Poprawka: tryb adapter-testu na rozłącznych kawałkach FIT (np. 48 + 48 rekordów, z `--tc`) wykonujący tę sekwencję dla obu modeli —
złapałby H1 bez dotykania TEST; w selfteście sztuczny `Site3` + `BW.equiv_check` (jak w mojej reprodukcji) oraz test dopasowania w
`collect3` (wpis dawcy przed wpisem odbiorcy → wybrany odbiorca).

**M5. Selekcja ignoruje G1, a G1 jest znane bez TEST — ryzyko utraty komórek.**
`tier3.py:109–114`: L\* = argmax mediany; jeśli transkoder L\* nie przejdzie G1 (Qwen L22 = 0,44 przy progu 0,50; pozostałych warstw
nikt nie mierzył), komórka przepada, choć inny kandydat mógł mieć sygnał i dobry TC. Przy wymogu ≥ 6/8 testowalnych to realna utrata
mocy. Do decyzji autora/C: pobrać wszystkie 8 plików (≈7 GB, mieści się) i wybierać argmax wśród kandydatów spełniających G1 oraz
G3-FIT (G1 liczone na zwykłym tekście, bez FIT/TEST — nie wprowadza przecieku). Jeśli zostaje jak jest — dopisać w §8.

## LOW

- **L1.** `tier3.py:161`: `json.dump(sel,open(tmp,'w'))` bez zamknięcia pliku przed `os.replace` (działa tylko dzięki zliczaniu
  referencji CPython; na Windows otwarty plik = `PermissionError`). Użyć zaimportowanego `save_json`.
- **L2.** `tier3.py:76–77` (`fvu_text`): `[0,1:]` „bez BOS”, ale tokenizer Qwen3 nie dodaje BOS (sprawdzone: `bos_token_id=None`) —
  w Qwen odpada pierwszy prawdziwy token. Nieszkodliwe, ujawnić w aneksie §3.
- **L3.** `tier3.py:52`: `n_dead` liczone, nigdzie nie raportowane. Sprawdziłem: Llama L8/10/13/14 — 0 martwych kanałów
  (min |gain| ≥ 0,085), więc `to_resid` jest bezpieczne; Qwen L14/18/22/25 mają 3/2/1/1 (dotyczy tylko próby `no_gain`).
  Dodać `assert s.n_dead==0` w trybie `resid` i `n_dead` do słownika `gate`.
- **L4.** `tier3.py:182,191`: `do_run` nie sprawdza kompletności `SELEKCJA_T3.json` (brak modelu → `KeyError` po zrobieniu Llama).
  Asercja na starcie: wszystkie `FAM3` × `READOUTS` obecne.
- **L5.** `tier3.py:202`: w `result_T3.json` pole `verdict_bez_replikacji` (z zamrożonego `analyze`) liczy N−1 = 7 i
  `niepoliczone = −1` — bez znaczenia dla T3; pominąć w raporcie (w `result_T123.json` N−1 = 27 jest poprawne).
- **L6.** Aneks §1: „L13 wszystkich modeli, część L22” — faktycznie 8× L13 (1b, 2b), 3× 1b L22, 1× 2b L22, 2× 270m L15 (ioi, sva).
- **L7.** Aneks §4: G2-FIT/G3-FIT to NOWE bramki twarde (PREREG ma G2/G3 na TEST) — nazwać je tak wprost (AGENTS: twarde vs
  doradcze). Trafność natywna nie zależy od warstwy, więc G2-FIT rozstrzyga się per (model, odczyt).
- **L8.** `waiter_bwide3.py:40`: faza `--select` (z pobieraniem do kilku GB) bez limitu czasu; dodać `timeout=` → `FAIL_SELECT_TIMEOUT`.
- **L9.** `tier3.py:100`: na początku `collect3` ustawić `site.rows_s=None` (po nieudanym collect nie zostaje stara skala).
- **L10.** Brak prognoz prospektywnych dla T3 — ujawnione; tanio dodać `PROGNOZY_T3.json` (8 komórek) w commicie zamrożenia.
- **L11.** `git status` pokazuje zmodyfikowany `analysis/B_wide_20261121/FROZEN.json` (cały plik w diffie — wygląda na końce linii);
  nie wciągnąć go do commita zamrożenia T3.

## Sprawdzone i w porządku

- Orientacje: `W_enc`/`W_dec` [d_tc, d_model] (Llama 131072×2048, Qwen 163840×1024), `We = W_enc.T`, `a @ W_dec`; `W_skip` wybierane
  regułą min-FVU (0,30 vs 15,8 — jednoznacznie `x @ W_skip.T`); brak progu w plikach (ReLU). Gain RMSNorm = `weight` (nie 1+w).
- `collect3`: cztery wpisy na collect (odbiorca pełny, dawca pełny, odbiorca od L, dawca od L); dopasowanie całego tensora [B,H] do `z`
  nie może trafić w dawcę (wymagałoby identycznych z dla wszystkich wierszy), wpis z `layer_inputs` odbiorcy jest równoważny;
  hak `_capture` jest po `_zin` Patchera, a przy ZSET/`ys` `cap is None` (bez narastania pamięci).
- `rows_s` FIT vs TEST: w `run_cell` każdy `predictions` poprzedza `collect` właściwego zbioru (także przy wznowieniu z `fit/*.json`);
  jedyny wyjątek to podzbiór w `equiv_check` (H1).
- Selekcja: tylko rekordy FIT, statystyka = ta sama co G2/G3 (mediana |Δy| natywnej przy c=1, znak base), żaden predyktor nie wchodzi;
  remis → mniejsze L (selftest); zapis atomowy per model przed TEST, wznowienie pomija gotowe modele; `--run` wymaga pliku selekcji.
- Liczby: 48 jednostek = 8 komórek × 6 dawek; N = 8 (T3) i 28 (łącznie); komórki nietestowalne z selekcji pisane w `--select`, więc
  wchodzą do stanu startowego `pilot_gate` (`u0`) i nie zaniżają s/jedn.; sonda `units_T3/*.json` nie liczy `units_T3/fit/`; kolejność
  rosnąca po L = najwolniejsze najpierw. `fam()` daje Llama i Qwen jako osobne rodziny (selftest).
- Czekacz: rc≠0 selekcji, PILOT_OVER, STOP, wyjątek → `BWIDE3_FAIL`; DONE tylko rc=0 i `result_T3.json`.

## Werdykt

PO_POPRAWKACH

## Re-recenzja (Fable 5.2, 23.11.2026, tylko zmiany; bez modeli)

Przeczytane ponownie: `tier3.py`, `ANEKS_TIER3_20261123.md`, `KOLEJKA_TIER3.md`, `tools/waiter_bwide3.py` (bez zmian),
`adapter_test_T3.json` (bez zmian). Uruchomione: `tier3.py --selftest` (PASS) i własny skrypt na sztucznym `Site3`.

- **H1 — ZAMKNIĘTE.** `tier3.py:108–115` (`equiv3`, `BW.equiv_check=equiv3`): podmiana aktywna, zamrożony `equiv_check` przechodzi
  przez `site.tc` na 32 wierszach bez `RuntimeError`, `rows_s` wraca do 256 wierszy po wyjściu (sprawdzone na sztucznym `Site3`).
- **H3 — ZAMKNIĘTE.** `tier3.py:55–56` (`_hk`, `close`), wołane w `do_run` przed `del site` i w `select_model`: po `close()` hak jest
  zdjęty, a obiekt zwalniany (sprawdzone słabą referencją).
- **H2 — ZAMKNIĘTE jako ujawnienie.** Docstring i aneks §3 mówią teraz wprost, że dla c ∉ {0,1} `norm(r_c) ≠ z_c`, z kierunkiem
  stronniczości; `--analyze` dopisuje `verdict_bez_llama` (N = 24 — poprawne: 20 + 4 komórki Qwen). Diagnostyka cos/rms(u_c) w `gate`
  i wariant czułości nie zostały dodane — były zaleceniem, nie warunkiem; wynik Llama pozostaje „słabszym dowodem”, jak napisano.
- **M1 — ZAMKNIĘTE** (§5: „rozszerzony”, nie zastępuje T1+T2; arytmetyka ujawniona). Drobiazg: §1 nadal mówi „przestaje zależeć od
  jednej komórki gemma-2” — prawdziwe tylko dla P (dla R/U gemma-2 ma 3 TAK).
- **M3 — ZAMKNIĘTE w części istotnej** (rewizje HF przypięte w `FAM3`, `download` z `revision=`). Zostaje: brak sha256 użytych plików
  w logu i brak asercji tożsamości Llama (LOW).
- **M5 — ujawnione w §8.** Wystarczy.

Pozostałe, nieblokujące (do zrobienia w commicie zamrożenia albo zaraz po):
1. **M4 — brak artefaktu.** Test ścieżki `run_cell` na kawałkach FIT 48+48 (G4 6,7e-6 / 7,6e-6) jest opisany w aneksie §7, ale ani
   skrypt, ani wynik nie leżą w repo (`adapter_test_T3.json` ma nadal 4 wpisy z n=8, `adapter_test` w `tier3.py` bez zmian). Tej liczby
   nie mogłem przeliczyć — w tej części re-recenzja jest doradcza. Zapisać skrypt i wynik (JSON) obok aneksu.
2. **M2 — czekacz bez zmian.** Nadal `Q.ready_key` bez przeładowania modułu, bez `waiter_guard`, `sys.executable`. `KOLEJKA_TIER3.md`
   pkt 6 pisze „jeśli kolejka ma `Q.check`/`waiter_guard`/`Q.PY`” — ma (sprawdzone w `queue_chain.py`), więc albo przepiąć teraz
   (dwie linie), albo nie wpisywać czekacza na listę plików zamrożonych, skoro ma być zmieniany przy wpinaniu. Format w pkt 6:
   `STOP_FILES['bwide3'] = ['B_wide_20261121/STOP_BWIDE3']` (lista ścieżek względnych, nie `D/'STOP_BWIDE3'`).
3. LOW L1, L3, L4, L8, L9 bez zmian (żadna nie zmienia wyniku naukowego).

Blokerów brak: obie usterki wywracające bieg (H1, H3) są naprawione i sprawdzone, a ograniczenie H2 i adaptacyjny charakter
rozszerzenia (M1) są ujawnione przed TEST.

**Werdykt re-recenzji: GOTOWE_DO_ZAMROŻENIA**

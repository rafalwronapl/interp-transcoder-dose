# Recenzja B-NATCMP (Opus, 25.11.2026) — przed zamrożeniem

Zakres: PREREG.md, cmp.py, PROGNOZY.json, KOLEJKA_WPIECIE.md, tools/waiter_bnatcmp.py; interfejsy zamrożonych B_wide/run.py, tier3.py,
ext_B/run.py, extlib.py; logi B-WIDE log_T1/T2/T3. Uruchomione tylko `cmp.py --selftest` → `SELFTEST NATCMP PASS`
(IG k=1/4/8/64: 0.030/0.0016/0.0004/0.0; Taylor 0.254; HVP2 0.123). Żadnego modelu nie uruchamiano, plików nie edytowano.

**Werdykt: PO_POPRAWKACH** (brak BLOCKER; 3× MEDIUM — drobne, do poprawy przed tagiem; reszta opcjonalna).

## Co sprawdzone i poprawne
- **Kolejność collect FIT→TEST (Site3/rows_s):** `run_cell` (l. 67–69) robi FIT collect → `choose_conv` → `fit_stage` → TEST collect; `collect3`
  ustawia `rows_s` przy każdym collect, więc `choose_conv`/`fit_stage` widzą skalę FIT, a predykcje/IG/HVP/`site.tc(z+v)` — skalę TEST
  (256 wierszy). Druga komórka Qwen (ten sam site L22) zbiera FIT na nowo — OK.
- **Podmiany tier3:** import `tier3` podmienia `XB.collect=collect3` i `BW.equiv_check=equiv3`; cmp.py woła `XB.collect` i `BW.equiv_check`
  przez atrybut modułu — trafia w wersje T3 (Llama/Qwen ok, Gemma → oryginał). `equiv_check` przywraca `set_readout(R)` na końcu.
- **fit_stage(select=False):** zwraca `(FIT, {})`; klucze `FIT[(t,c)]=(model,rms)` dla wszystkich DOSES; użycie `BW.ridge_pred(mdl, x/rms)`
  identyczne z zamrożonym `run_cell` (l. 136 run.py).
- **predictions / ys:** `XB.predictions` → numpy native/taylor/tc/x; `XB.ys(P,site,C,dl)` z 7 deltami (numpy) → `torch.tensor` w środku, OK.
  `zero` = 0 analitycznie zamiast forwardu — różnica wobec B-WIDE tylko numeryczna (oba przejścia z `run_from_patch` są identyczne), OK.
- **IG (l. 31–36):** reguła środkowa t_j=(j−½)/k, Σ(1/k)·J(z+t_j v)v → ∫₀¹J(z+tv)v dt = f(z+v)−f(z). Błąd O(1/k²) — selftest to potwierdza.
- **HVP2 (l. 37–41):** g(u)=J(u)v; jvp(g,z,v) = d/dt J(z+tv)v|₀ = D²f(z)[v,v]; wynik Jv+½D²f[v,v] = Taylor 2. rzędu. Poprawne; dokładne dla f kwadratowej.
- **Batchowość:** wejście [256,H] (ost. token), MLP i RMSNorm działają wierszowo, więc jvp na całej partii = jvp per wiersz. Gemma `fn=post∘mlp`
  zgodne z `Site.f/taylor`; Site3 `fn=mlp` zgodne z `Site3.f/taylor`. GELU-tanh/SiLU/RMSNorm są C², więc jvp∘jvp dobrze określony.
  Pamięć: pośrednie 256×9216 fp32 ≈ 9 MB — pomijalne.
- **Kryteria:** Wilson 95% (6/6 → dolna 61%, 5/6 → NIEROZSTRZYGNIĘTE, 0/6 → OBALONE) i klasy zgodne z §4; „TAK” = CI hi<0 na kontraście
  rel_rms(a)−rel_rms(b), bootstrap blokowy po `block` (B=4999, `extlib.block_ci`); n = komórki testowalne wg G2/G3 z B-WIDE; czułości i Brier zgodne.
- **Komórki:** wszystkie 6 istnieją w result_T123 (5× R=TAK, Qwen ioi R=PRZEGRANA); Llama ioi = L14 zgodnie z SELEKCJA_T3.
- **Czas:** z logów B-WIDE na komórkę (FIT z odczytami wyboru + TEST + 2× null perm 32): 270m pronoun ~4,5 min, 1b capital ~10,5, 2b sva ~22.
  Tu odpada 6 odczytów FIT wyboru i 64 forwardy nulla, dochodzą 2 odczyty/dawkę (7 zamiast 5) + IG/HVP na 1 warstwie (sekundy).
  Szacunek 1,5–2 h jest raczej zawyżony (realnie ~1–1,5 h); limit 3 h bezpieczny. RAM jak T2 (2b) — 7 GiB OK.
- **Czekacz:** wierne odwzorowanie `waiter_bwide2x.py` (bez faz 0/1, które tu nie mają sensu): stała ścieżka PY, FROZEN → 3× ready_key,
  STOP, DRY, `finish`, kody rc 0/3, `waiter_guard`. OK.

## MEDIUM
**M1. Pilot mierzy najszybszy model (cmp.py l. 19–20, 174; waiter l. 12).** `pilot_gate` ekstrapoluje z 6 pierwszych jednostek, a pierwsza jest
komórka gemma-3-270m (~5 min) — prognoza czasu wyjdzie ~4× za niska, więc bezpiecznik „projekcja > limit” jest martwy. B-WIDE świadomie dawał
najwolniejszy model na początek („1b najpierw: pilot mierzy najwolniejszy”). **Poprawka:** przestawić CELLS tak, by pierwsza była gemma-2-2b L22 sva
(albo Llama L14 ioi); kolejność komórek nie wpływa na wynik.

**M2. KOLEJKA_WPIECIE.md pomija `WAITER['bnatcmp']`.** W queue_chain.py l. 678 każdy krok ma wpis WAITER (`WAITER['bwide2x']=...`), a instrukcja
wpięcia go nie zawiera — restart/monitoring zależnego czekacza może nie znaleźć skryptu. Również `PREV[<następny po bwide2x>]` = obecnie `e3b`
(l. 399: `PREV['e3b']='bwide2x'`). **Poprawka:** dopisać `WAITER['bnatcmp'] = 'tools/waiter_bnatcmp.py'` i jawnie `PREV['e3b'] = 'bnatcmp'`
(lub inne miejsce wg decyzji C).

**M3. „Kontrola negatywna” (Qwen ioi) liczy się do H1–H3 (PREREG §2, §4; cmp.py l. 110–113).** W tej komórce TC przegrał już z Taylorem,
więc IG<TC jest tam niemal pewne — dla H1 to nie kontrola negatywna, tylko komórka najłatwiejsza, i podnosi k. Przy regule 6/6 sprawy to nie
psuje (i tak trzeba 6/6), ale opis jest mylący. **Poprawka (tekst PREREG):** nazwać ją „kontrolą odwrócenia rankingu Taylor/TC”, a jako
analizę główną wskazać n=6 z czułością bez niej (już liczoną), albo odwrotnie — zdecydować z góry i zapisać, który wariant jest główny.

## LOW
- **L1 (l. 74):** `t_base` nieużywany; `timed(...,1)` dla predictions zbędny — usunąć lub zapisać do `sec`.
- **L2 (l. 79):** IG/HVP mierzone 1× bez rozgrzewki (pierwsze wywołanie `torch.func.jvp` niesie narzut), a native/taylor/tc medianą z 3 —
  pomiar czasu niesymetryczny. Propozycja: jedno wywołanie rozgrzewkowe (np. `hvp2` na 2 wierszach) przed pętlą dawek albo mediana 3 dla wszystkich
  (koszt ~sekundy). PREREG §3 opisuje obecny stan, więc to tylko jakość pomiaru kosztu.
- **L3 (l. 17):** `SEED=20261125` niewykorzystany (bootstrap używa `block_ci(seed=0)`); deterministyczne, ale albo usunąć, albo przekazać `seed=SEED`.
- **L4 (l. 67):** SystemExit z G1 zatrzymuje cały bieg (B-WIDE oznaczał komórkę jako nietestowalną). Świadome i opisane w komentarzu; przy
  wznowieniu błąd się powtórzy. Wystarczy odnotować w PREREG §5, że błąd G1 = FAIL kroku.
- **L5 (PREREG §1):** IG tutaj zwraca wektor Δf (bez rozkładu na cechy), więc dopisek „atrybucyjna, addytywna po cechach wejścia” jest mylący;
  lepiej „całka po ścieżce jakobianu (IG bez sumowania po cechach)”.
- **L6 (PREREG §5):** szacunek czasu można obniżyć do ~1–1,5 h (patrz wyżej); nie wpływa na nic.
- **L7:** `vec_rel` dzieli przez normę Frobeniusa natywnego Δ (zbiorczo), a §4 mówi „rel. błąd wektorowy” — doprecyzować w PREREG.

## Podsumowanie
Kod poprawnie używa zamrożonych interfejsów, a matematyka IG/HVP2 jest poprawna i działa na partiach dla obu adapterów. Kryteria zgadzają się
z PREREG. Przed tagiem warto zmienić kolejność komórek (M1), uzupełnić wpięcie do kolejki (M2) i doprecyzować rolę komórki Qwen ioi (M3).
Po tych zmianach: GOTOWE_DO_ZAMROŻENIA.

# Recenzja adwersarialna EXT-B (PREREG.md, run.py, extlib.py) — Opus, 19.11.2026

**Werdykt: CHANGES_REQUESTED**

Kod jest w większości poprawny (`python run.py --selftest` przechodzi: wszystkie testy extlib i run są true). Główny problem leży w logice nullu. Po zmianie werdyktu HB3 i dodaniu nullu dopasowanego do czułości odczytu protokół można zamrozić. Modeli nie uruchamiałem.

## A. Czy nowe nulle odpowiadają na zarzut z maila 77 — NIE w obecnej postaci (usterka krytyczna)

**A1. Kierunek trudności nulli jest odwrócony (PREREG.md:22, run.py:138-139).** Heimersheim/Mendel i Lee/Heimersheim pokazali, że kierunki izotropowe są *mniej* czułe niż kierunki dopasowane do rozkładu. Z tego wynika:
- „błąd TC szkodzi mniej niż izotropowy” jest twierdzeniem *trudniejszym* do spełnienia niż „szkodzi mniej niż cov-random”;
- null N2 (cov) jest więc poprzeczką *łatwiejszą*. Teza B v18 (TC < iso) praktycznie gwarantuje TC < cov.

Gałąź werdyktu „TYLKO WOBEC IZOTROPOWEGO → osłabić” jest przez to prawie nieosiągalna przez N2, a sukces wobec cov nic nie dodaje. Zarzut z maila 77 nie podważa samej nierówności TC < losowy. Podważa (a) kontrast „przeciwny kierunek niż SAE” (dla SAE pod lepszym nullem patologia znika) i (b) interpretację „błąd leży z dala od kierunków czułych odczytu”. Żaden z tych punktów nie jest testowany.
Poprawka: przepisać HB3 tak:
1. N2 cov raportować jako *kalibrację* tego, jak szkodzi kierunek z rozkładu, a nie jako warunek odporności. Wynik cov ≫ iso potwierdza tylko, że iso jest łagodny.
2. Dodać **N4, null dopasowany do czułości odczytu**: g_i = ∂(logit she−he)/∂(wyjście MLP L) w punkcie natywnie spatchowanym (jeden VJP przez ogon albo różnica skończona w kilku kierunkach). Raportować s_i = cos²(e_i, g_i) dla TC w porównaniu z rozkładem s dla iso (oczekiwane 1/H), cov i perm. N4 to losowy kierunek o normie ‖e_i‖ i *tym samym* |cos(·,g_i)| co e_i (składowa wzdłuż g_i zachowana, reszta losowa w dopełnieniu). Jeśli TC ≈ N4 w MSE odczytu, to całą „korzystność” wyjaśnia mała projekcja na g, co wprost mierzy zdanie artykułu „consistent with, but not a measurement of, an error lying away from readout-sensitive directions”. Jeśli TC ≪ N4, w grę wchodzą efekty nieliniowe ogona.
3. Teza „korzystna orientacja” wymaga: TC < p05 iso (replikacja z K=32), TC < p05 perm, oraz s_TC istotnie < s_iso (bootstrap blokowy). Zdanie o SAE w B v18 i tak trzeba przeredagować na „wobec iso i perm; wobec dopasowanego do rozkładu nullu SAE także przestają być patologiczne, więc kontrast nie jest rozstrzygający”.

**A2. N2 cov ma rząd ≤127 (run.py:102).** Σ pochodzi z 128 wierszy FIT (32 bloki × 4), a H=2304 (2-2b) albo 640 (270M). Null żyje więc w podprzestrzeni natywnych Δ, czyli dokładnie tam, gdzie zmienia się odczyt she/he. To null *maksymalnie szkodliwy*, a nie „cov-random” Lee/Heimersheim, którzy używają kowariancji aktywacji, a nie zmian wymuszonych interwencją. Poprawka: Σ = kowariancja czystych wyjść MLP f(z) na wszystkich tokenach FIT (pełny rząd albo shrinkage Ledoit-Wolf); obecny wariant nazwać N2b „span natywnych Δ” i traktować opisowo.

**A3. Perm miesza kierunki F2M/M2F (run.py:120, `groups=list(tpl)`).** Błędy rekordów odwrotnych mają w przybliżeniu przeciwny znak. Poprawka: `groups=[f"{r['tpl']}|{r['dir']}" for r in R]` (64 wiersze na grupę). Do PREREG dopisać interpretację: perm testuje *specyficzność rekordu*. Porażka wobec perm (TC ≈ perm) NIE obala tezy na poziomie artefaktu („błędy tego TC ogólnie omijają kierunki czułe”), tylko pokazuje, że korzyść nie jest dopasowana do rekordu. Obecny drzewiec (run.py:138-139) traktuje tę porażkę jak osłabienie tezy, co jest błędem kategorii.

**A4. Kryterium p05 z K=32 (run.py:136).** Statystyka porównuje jedną liczbę z 32 losowaniami, bez niepewności po blokach. Poprawka: dodać p = (1+#{null ≤ TC})/(K+1) i bootstrap blokowy różnicy MSE TC − mediana nulla (te same rekordy, losowania stałe).

## B. Poprawność kodu

- **B1. run.py:46-47, deepcopy modułów meta kopiuje haki.** `copy.deepcopy(lay.mlp)` przenosi `_forward_pre_hooks` z down_proj (Patcher._down(L) i Stream._mk_down(L)), a `post_feedforward_layernorm` przenosi Patcher._mout(L). Dziś to nieszkodliwe, bo P.clear() działa po każdym run_from_patch, a S.capture=None. Wystarczy jednak ustawić ZSET/MREC przed `site.f` (np. pilot:146, gdzie ZSET jest ustawione obok), żeby f(z) zostało po cichu zmodyfikowane. Poprawka: po deepcopy `for m in [*s.mlp.modules(), *s.post.modules()]: m._forward_hooks.clear(); m._forward_pre_hooks.clear()`. Ładowanie wag przez to_empty + load_state_dict jest poprawne.
- **B2. Normy Gemma (1+w), run.py:48, 53.** Poprawne dla Gemma-2 i Gemma-3 (RMSNorm z x·(1+w)). Brak zabezpieczenia przed |1+w|≈0. Dodać assert `s.gain.abs().min()>1e-3` albo raportować min.
- **B3. Konwencja wejścia transkodera i FVU (run.py:55-60).** README Gemma Scope: wzmocnienie pre-MLP norm jest *wtopione w macierze MLP*, a transkoder jest trenowany „just after the pre-MLP RMSNorm” na modelu po złożeniu, czyli na x̂ BEZ (1+w). Oczekiwana konwencja to `no_gain`. Reguła FVU bez odczytu jest uczciwa, ale trzeba dodać próg bezpieczeństwa: STOP, jeśli min FVU > 0,5 albo obie konwencje różnią się < 10% (artefakt źle wczytany). Do PREREG dopisać prognozę (2-2b: no_gain; 270M: with_gain, bo `hf_hook_point_in` = wyjście pre_feedforward_layernorm). Wybór przeciwny niż prognoza to sygnał do kontroli, a nie wynik. Cel transkodera (wyjście po post-FFN norm) zgadza się z `Site.f`. FVU z mianownikiem po centrowaniu jest w porządku.
- **B4. JVP (run.py:51-52).** Poprawny (torch.func.jvp przez mlp i post-norm, liniowy w d). Haki skopiowane w B1 też przechodzą przez jvp, co jest kolejnym powodem, żeby je wyczyścić.
- **B5. Haki MADD/ZSET (extlib.py:39-50).** Poprawne: MADD na wyjściu post_feedforward_layernorm, ostatni token. ZSET/ZOUT na wyjściu pre_feedforward_layernorm. Indeksowanie L−l w run_from_patch i pełne L w pełnym forward (pilot) jest spójne. Test równoważności z pilota (≤2e-3) dobrze to weryfikuje i jest warunkiem koniecznym. Uwaga: przy lewym paddingu „ostatni token” = −1, więc OK.
- **B6. Ridge (run.py:100, 113).** Poprawny i bez przecieku (FIT rms przeniesiony do TEST). Uwaga do PREREG: x = c·d, więc dopasowania dla różnych dawek są tylko przeskalowaniem tej samej mapy (różnią się przez λ i nieliniowość celu). Rozwiązuje się liniowy układ H×H (2304²), co jest tanie. 64 wiersze na szablon przy H=2304 oznaczają, że ridge to praktycznie interpolacja minimalnej normy. Zgodne z „Ograniczeniami”.
- **B7. collect (run.py:65-68).** Dwa dodatkowe przebiegi ogona tylko po to, żeby odczytać z/m0, choć z dało się złapać hakiem MREC w layer_inputs. Drobna nieefektywność, nie błąd.
- **B8. Zgodność z B.** B v18 mierzył null przy c=1 na so/when z jednym losowaniem. Tutaj K=32, nowe bloki i dodatkowo c=0,05, czyli zgodnie. Brakuje nullu dla ridge (w artykule ridge ≈ losowy). Dodać ridge jako drugi „predyktor kontrolny” w N1/N4 (koszt +2×K wariantów), bo bez tego nie wiadomo, czy nowe nulle odróżniają cokolwiek.

## C. Progi, werdykty, czasy
- HB1/HB2: znaki różnic i warunek `hi<0` są poprawne (run.py:130-131).
- HB3 (run.py:137-139): przebudować zgodnie z A1–A4. Obecny selftest `decide` sprawdza tylko gałąź pozytywną. Dodać syntetyki dla gałęzi „tylko iso” i „brak”.
- Czas: ≈222 warianty × 256 rekordów, pilot liczy ETA poprawnie (run.py:148). N4 dodaje 1 VJP na rekord i K wariantów na dawkę (≈+15%). Próg eta_h ≤ 3 h jest rozsądny. Uwaga: Stream przeładowuje wagi ogona z dysku w każdym przebiegu, więc ETA z pilota jest wiarygodniejsza niż szacunek a priori.

## Do zrobienia przed FROZEN.json
1. HB3 przepisać (A1, A3-interpretacja): cov jako kalibracja, perm po tpl×dir, N4 dopasowany do czułości odczytu + cos²(e,g).
2. Σ z kowariancji aktywacji (A2), obecny wariant jako N2b opisowo.
3. Wyczyścić skopiowane haki w Site (B1). Dodać guardy gain/FVU i prognozę konwencji (B2, B3).
4. Dodać p-rangę i bootstrap dla nulli (A4), null dla ridge (B8), syntetyki gałęzi werdyktu.

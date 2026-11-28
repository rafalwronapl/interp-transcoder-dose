# PREREG B-WIDE2 (25.11.2026, decyzja C „a, b i c”) — prospektywny test reguły dawki na świeżych komórkach + naprawa wejścia TC Llamy

Etykieta: `TEST`. Zamrożenie = commit + tag `freeze/B_wide2/20261125` (`FROZEN.json`). Kod: `bwide2.py` (importuje zamrożone
`analysis/B_wide_20261121/run.py`, `tier3.py`, EXT-B). Prognozy: `PROGNOZY.json` (przed jakimkolwiek pomiarem, także przed selekcją).
Uruchamia czekacz `tools/waiter_bwide2x.py` (klucz kolejki `bwide2x`) — **nie wpięty**, priorytet ma E3 (`KOLEJKA_WPIECIE.md`).

## 1. Po co i co wiadomo przed
B-WIDE (T1+T2 prereg, T3 post hoc; `analysis/B_wide_20261121/WYNIK_T3.md`): 28 komórek, 12 testowalnych; Taylor < TC przy c = 0,05 w 12/12,
TC < Taylor przy c = 1 w 11/12, ridge < TC przy c = 1 w 4/12; reguła dawki z FIT bije najlepszą stałą metodę wybraną post hoc w 11/12;
reguła skalibrowana leave-one-model-out (`analysis/B_lomo_20261125/`, eksploracja) jest w 5/5 foldach ta sama — **Taylor dla c ≤ 0,25,
TC dla c ≥ 0,5** — i bije najlepszą stałą post hoc w 10/12. Słabości: 16/28 nietestowalnych (14× brak sygnału G3 w warstwach z góry),
T3 post hoc, werdykt wg progu n ≥ 12 arbitralny (decyzja C 25.11: raportujemy % z CI), wejście TC Llamy nie jest dokładne dla c ∉ {0, 1}.
B-WIDE2 odpowiada na trzy pytania prospektywnie: (i) czy wzór R i reguła U powtarzają się na **nowych warstwach**; (ii) czy **zamrożona
reguła przeniesiona** (bez FIT danej komórki) bije najlepszą stałą metodę; (iii) (c) czy wynik Llamy zostaje przy dokładnym wejściu TC.

## 2. Komórki (świeże) i wybór warstw na FIT tylko spośród reagujących
- Modele i kandydaci (warstwy z publicznym TC, **nieużyte w B-WIDE**): Llama-3.2-1B L9, L11, L12, L15; Gemma-3-1B L7, L17;
  Gemma-2-2B L17, L20, L24; Qwen3-0.6B L20, L23, L24, L26; Gemma-3-270M L9, L12. Odczyty: pronoun, sva, capital, ioi (jak B-WIDE).
- TC: Gemma Scope 2 `l0_medium` (1B, 270M; jak T1), Gemma Scope 2B transcoders `width_16k` z average_l0 najbliższym 60 w skali log
  (reguła odtwarza wybory T2: L13→48, L22→68; selftest), circuit-tracer Llama/Qwen (jak T3). Rewizje HF przypięte w kodzie.
- **Selekcja (FIT, 128 rekordów, tylko sygnał natywny):** dla każdego kandydata mediana |Δy| przy c = 1 i trafność natywna. Warstwa
  **reagująca** = G2-FIT (trafność ≥ 0,80) i G3-FIT (mediana ≥ 0,5). Dla (model, odczyt): L* = najsilniejsza reagująca (remis → mniejsze L);
  brak reagującej → komórka NIETESTOWALNA z powodem (liczy się w N).
- **Dobór do celu 15–20:** jeśli komórek z L* < 18, dobierane są drugie reagujące warstwy (kolejność modeli: Qwen, 270M, Gemma-2, Gemma-3-1B,
  Llama; odczyty w kolejności READOUTS) do 18, najwyżej 8. Komórki „extra” dzielą model i odczyt z „primary” (zależne) — raport także bez nich.
- `SELEKCJA.json` i `PLAN.json` zapisywane atomowo **przed** pierwszym TEST; selekcja nie patrzy na żaden predyktor.
- Rekordy, SEED, dawki (0,05; 0,1; 0,25; 0,5; 1; 2), predyktory (Taylor, TC, ridge per szablon, zero), nulle, bramki G1–G4 i klasy
  komórek R/P/U — **bez zmian** (zamrożony `run_cell`, `cell_verdict`). G3 na TEST może nadal odrzucić komórkę.
- Ujawnienie: rekordy FIT/TEST są **te same** co w B-WIDE (ten sam SEED i pula leksykalna); świeże są komórki (model × warstwa × odczyt) —
  żadna z tych warstw nie była mierzona żadnym predyktorem. Ten sam TEST dla innych warstw tego samego modelu był oglądany — B-WIDE2 jest więc **replikacją na sąsiednich warstwach** tych samych
rekordów, nie niezależną próbą (rec. Fable M3). Czułość: wynik osobno dla 8 par (model, odczyt) nietestowalnych w B-WIDE.

## 3. (c) Naprawa wejścia TC Llamy (`Site3R`) i test domykający
Transkoder Llamy czyta residual **przed** RMSNorm (`hook_resid_mid`). W B-WIDE operator interpolował wejście MLP po normie
(z_c = z + c(z_d − z)), a TC dostawał przeskalowany residual, który dla c ∉ {0, 1} nie jest przeciwobrazem z_c (ANEKS_TIER3 §3, rec. Fable H2).
B-WIDE2 dla Llamy używa operatora, który TC może przyjąć dokładnie (rec. Fable BT3 pkt 2): **r_c = r + c(r_d − r)**, wejście MLP = norm(r_c),
skip residualny nietknięty. f(r) = mlp(norm(r)); Taylor = JVP (mlp∘norm) w r; TC dostaje dokładnie r_c; ridge na Δr. Dla c = 0 i c = 1 identyczna
jest sama ingerencja (wejście MLP); wejście TC (skala dawcy zamiast odbiorcy), Taylor i ridge zmieniają się także przy c = 1 (rec. Fable M2). G4: natywne Δ wstawione na wyjściu MLP == pełny forward z wejściem MLP = norm(r + d) (≤ 2e−3).
Przed selekcją czekacz uruchamia `--adapter-test` (Llama L13, 8 rek. FIT sva; ok = f(r) == m0, norm(r_d) == z_d, G4, Taylor przy c = 1e−3);
niepowodzenie = FAIL kroku.
**Test domykający:** 4 testowalne komórki Llamy z T3 (L10 capital, L13 sva, L14 ioi, L14 pronoun), te same rekordy, operator `Site3R`
(`units_close/`, osobno od głównej analizy). Zastrzeżenie Llamy z B v22 jest usunięte, jeśli R TAK w k/4 z dolną granicą Wilsona ≥ 50%
(tj. 4/4); inaczej zostaje. Raport: błąd TC przy c = 0,05 i c = 1 przed/po.
Uwaga: zmiana operatora zmienia samą ingerencję dla c ∉ {0, 1} (interpolacja w residualu, nie w z) — porównujemy wzór, nie liczby.

## 4. Hipotezy i kryteria (procent z CI, bez minimalnego n)
Jednostka = komórka testowalna (k/n), mianownik zaplanowany N podawany zawsze (k/N). Przedział: Wilson 95%.
Klasa dla H-R, H-U, H-UT, H-P (bramki twarde; reszta doradcza): **WSPARTE (małe n)** (niezależnych jednostek jest 5 modeli), gdy dolna granica ≥ 50%; **OBALONE**, gdy górna < 50%; inaczej **NIEROZSTRZYGNIĘTE**.
(50% = „w większości komórek”; to próg merytoryczny, nie minimum liczby komórek.)
- **H-R (zmiana rankingu):** odsetek komórek z R = TAK (klasa z `cell_verdict`: CI blokowe Taylor<TC przy 0,05, TC<Taylor i TC<zero przy 1).
- **H-UT (główna nowość, prospektywna):** zamrożona reguła przeniesiona (Taylor c ≤ 0,25, TC c ≥ 0,5) ma niższy średni (6 dawek) rel. RMS
  na TEST niż najlepsza stała metoda wybrana **po** obejrzeniu TEST tej komórki. Odsetek komórek.
- **H-U:** reguła z FIT danej komórki bije każdą stałą metodę (klasa U z `cell_verdict`).
- **H-P:** TC najlepszy przy c = 1 (klasa P). Oczekiwane niewsparte; raportowane.
- Opisowo: Taylor<TC przy 0,05; TC<Taylor przy 1; ridge<TC przy 1 (k/n, %, CI).
Wynik: `result.json` (`kryteria.glowne`), czułość: bez Llamy, tylko komórki primary, bootstrap klastrowy po modelach (9999, percentyl) —
komórki dzielą modele, więc Wilson jest optymistyczny; rozbieżność między Wilsonem a CI klastrowym raportujemy w tekście.
Werdykt formalny nie zależy od CI klastrowego; ten raportujemy obok.

## 5. Prognozy przed biegiem
`PROGNOZY.json` (zamrożone przed selekcją): liczba komórek testowalnych, odsetki dla H-R/H-U/H-UT/H-P i opisowych, wynik testu domykającego.
Ocena: czy wynik wpada w przedziały prognozy (opisowo, bez wpływu na werdykt).

## 6. Czas, zasoby, procedura
Pilot czasu `tools/pilot_gate.py` (tryb B; jednostka = komórka × dawka; zapis po każdej jednostce, wznowienie). Szacunek: komórka Gemma/Qwen
≈ 15–45 min, Llama ≈ 30–100 min; ≈ 18–20 komórek + 4 domykające; pilot T3 ≈ 520 s/jednostkę × 132–144 jednostki ≈ **19–21 h** (rec. Fable L1); limit **22 h** (pilot_gate ×1,5 = 33 h → PILOT_OVER).
Kolejność: Llama (świeże i domykające razem, jeden załadunek modelu; pilot zachowawczy), Gemma-3-1B, Gemma-2, Qwen, 270M. RAM: próg kolejki 6 GiB.
Dysk: ≤ 4 TC Llamy (1,08 GB), ≤ 4 Qwen (0,67 GB), Gemma ≤ 0,3 GB/warstwę; ≤ 9 GB.
Fazy czekacza: adapter-test → `--select` (selekcja, plan, pobranie TC, jednostki nietestowalne) → pilot_gate → `--run` → `result.json`.

## 7. Ograniczenia (znane przed)
Te same rekordy co B-WIDE; komórki dzielą 5 modeli (zależne); wybór najsilniejszej reagującej warstwy zawęża wniosek do „warstw z silnym
sygnałem odczytu”; komórki extra dzielą model i odczyt z primary; reguła przeniesiona została wyznaczona z danych B-WIDE (prospektywna tylko
względem B-WIDE2); Gemma Scope 2 ma tylko 4 warstwy z TC na model (mało kandydatów dla Gemma-3); Qwen po post-treningu; operator Llamy
różni się od reszty dla c ∉ {0, 1}.

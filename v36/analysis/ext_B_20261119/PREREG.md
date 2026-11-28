# PREREG EXT-B — dawka × wierność transkodera w Gemma-2 + mocniejszy null orientacji błędu (19.11.2026, SZKIC)

Artykuł: papers/B_v18_20261118 (Gemma-3-270M L15: transkoder 10,11% vs Taylor 129,96% przy pełnej dawce, odwrócenie przy 0,05; Gemma-3-1B L22: przecięcie bez trafności; teza posthoc: błąd transkodera szkodzi odczytowi mniej niż izotropowy losowy błąd tej samej normy, JEDNO losowanie na rekord).
Gemma-3 już jest w B, więc „inna rodzina” = Gemma-2 (inna generacja, Gemma Scope v1, transkodery trenowane osobno). Transkoder L22/16k/l0=68 JEST na dysku (302 MB), także L13 — brak pobierania. Rezerwa: Llama-3.2-1B z publicznymi transkoderami (circuit-tracer) — tylko jeśli Gemma-2 niewykonalna; wymaga pobrania (~2 GB/warstwę), decyzja C.

## Ryzyko z maila 77 (PODSUMOWANIE_PRACE_POKREWNE §3) — ocena
Kontrola w B v18 NIE jest odporna: izotropowy null tej samej normy jest dokładnie tym, który Heimersheim/Mendel i Lee/Heimersheim 2024 uznali za słaby (kierunki izotropowe są mało czułe), i ma 1 losowanie na rekord. Artykuł sam to zastrzega, ale teza „przeciwny kierunek niż dla SAE” wisi na tym nullu. Test dodaje:
- N2 cov: kierunki z N(0, Σ), Σ = kowariancja natywnych Δ (FIT, ta dawka) — „cov-random” Lee i Heimersheim;
- N3 perm: błędy transkodera INNYCH rekordów (ten sam szablon i dawka, permutacja bez punktów stałych) — null dopasowany do rozkładu błędów samego artefaktu;
- N1 iso: dla porównania z artykułem; każdy null K=32 losowania, każdy wiersz przeskalowany do ‖e_i‖.
- Dotyczy też ARTEFAKTU Z ARTYKUŁU: B0 = gemma-3-270m L15 na nowych blokach (nie zapieczętowana kohorta; replikacja koncepcyjna).

## Przegląd nowości (4 kwerendy)
Gemma Scope (2408.05147), Gemma Scope 2 (transkodery Gemma-3), Lee i Heimersheim 2410.12555 (null cov-random), 2602.14111 (SAE vs losowe bazy). Nie znaleziono pomiaru zależności rankingu transkoder/Taylor od dawki w odczycie dla Gemma-2 ani nullu permutacyjnego błędów transkodera. Nowość ograniczona do przejrzanych prac.

## Protokół (oba modele)
Szablony so/when z B; bloki = pary imion (kobieta, mężczyzna) z puli labu bez imion korpusu B; FIT 32, TEST 64 bloki; rekord = blok × szablon × kierunek (F→M, M→F). Operator pełny z_c = z + c·(z_dawcy − z) na wejściu MLP (wyjście pre-FFN norm), ostatni token; c ∈ {0,05; 0,1; 0,25; 0,5; 1; 2}. Predyktory Δ wyjścia podwarstwy MLP (po post-FFN norm): Taylor (JVP), transkoder T(z_c)−T(z), ridge (FIT, szablon×dawka, λ=0,01, wejście / globalny RMS), zero. Odczyt: logit(she)−logit(he) przez natywną resztę; błąd = względne RMS wobec natywnej zmiany odczytu. Konwencja wejścia transkodera Gemma-2 (z wzmocnieniem normy czy bez — README Gemma Scope mówi o złożeniu wzmocnienia) wybierana regułą: mniejsze FVU na czystych z FIT (bez odczytu).

## Hipotezy (bootstrap 4 999 po blokach)
- HB1 przecięcie (gemma-2-2b): Taylor < TC przy 0,05 i TC < Taylor przy 1 (oba CI różnicy < 0).
- HB2 trafność: przy c=1 TC < zero i TC < ridge (CI < 0). Opisowo: wynik jak 270M (HB2 tak) czy jak 1B (HB2 nie).
- HB3 null (oba modele, c=1; c=0,05 opisowo): „orientacja korzystna” tylko gdy MSE_TC < 5. percentyl MSE z N2 ORAZ N3. Tylko wobec N1 → w B v18 osłabić zdanie o „przeciwnym kierunku niż SAE” do „tylko wobec izotropowego nullu”; żaden → usunąć tezę.
- Prognoza: HB1 tak (70%); HB2 tak (40%); HB3 270M: odporna wobec perm 45%, wobec cov 55%.

## Pilot czasu
`python run.py --pilot gemma-3-270m` i `--pilot gemma-2-2b`: 32 rekordy; równoważność „wstawienie natywnego Δ” vs pełny forward z podmianą z (≤2e-3); FVU obu konwencji → pilot_*.json z eta_h. Szacunek a priori: 270M 0,3–0,6 h, 2-2b 1,5–3 h (≈220 przejść ogona na rekord, 256 rekordów TEST). Bieg, gdy equiv_ok i eta_h ≤ 3 h; najpierw B0 (270M), bo wprost testuje tezę artykułu.

## Ograniczenia z góry
Jedna warstwa na model; nowe bloki, nie kohorta B; ridge na 64 wierszach; N2 zakłada rozkład normalny; perm ma tylko 128 rekordów na grupę.

## Poprawki po recenzji Opus (REVIEW_OPUS.md, 19.11)
HB3 przebudowane: izotropowy null jest NAJMNIEJ szkodliwy, więc „TC < iso” to wymóg minimalny (porażka → usunąć tezę); ODPORNA = także TC < p05 dla N2 (cov-random z kowariancji AKTYWACJI MLP, FIT — właściwy null Lee/Heimersheim) i N3 (perm w grupach szablon × kierunek); dawny cov z natywnych Δ (rząd ≤127) zostaje opisowo jako cov_delta. Wynik „TYLKO CZĘŚCIOWO” → zawęzić zdanie w B v18. Perm testuje specyficzność rekordu, nie artefaktu. STOP, gdy FVU wybranej konwencji > 0,5; prognoza konwencji: gemma-2-2b no_gain (README: złożone wzmocnienie), 270M with_gain. Haki czyszczone w kopiach modułów; klucze haków bezwzględne.
WDROŻONE (19.11 wieczór): N4 null dopasowany do czułości odczytu (zachowaj składową e wzdłuż g_i=∂odczyt/∂wyjście MLP, losuj resztę; raport cos²(e,g)) wymaga gradientu przez ogon — strumieniowanie zwalnia wagi, trzeba trwale załadować warstwy L..koniec (gemma-2-2b: 4 warstwy). P-ranga i bootstrap nulli oraz null dla ridge — dopisać.

## Uzupełnienie 19.11 wieczór (przed re-recenzją)
- N4 wdrożony: g_i z autogradu przez strumieniowany ogon (pilot sprawdza z różnicą skończoną, błąd względny < 5%); null zachowuje składową e wzdłuż g_i, resztę losuje ortogonalnie (K=32). Miara główna orientacji: średnie cos²(e_i,g_i) transkodera, p-ranga wobec cos² nulli iso/cov/perm (≤0,05 = „błąd z dala od kierunku czułego”). TC vs N4: p-ranga (opis nieliniowości ogona).
- p-rangi (1+#{null≤x})/(K+1) dla wszystkich nulli; bootstrap blokowy różnicy MSE_TC − średnie MSE nulla per wiersz; ten sam null (iso, perm) dla błędu ridge + cos² ridge — czy „korzystna orientacja” jest specyficzna dla transkodera.
- Zapis po każdej dawce, postęp %/ETA w log_<model>.txt; `--run` najpierw uruchamia pilot (jeśli brak) i egzekwuje bramkę (equiv_ok, eta_h ≤ 3 h).

## Poprawki po re-recenzji Opus R2 (REVIEW_OPUS_R2.md, 19.11)
- N2 cov: kowariancja aktywacji MLP z 128 wierszy FIT miała rząd ≤127 → shrinkage Ledoit-Wolf (lw_cov), pełny rząd; tylko ostatni token (nie wszystkie tokeny) — ograniczenie.
- g_i liczone w punkcie natywnie spatchowanym (dlt startuje od natywnego Δ danej dawki), zgodnie z R1 A1.2; test różnicą skończoną w pilocie sprawdza mechanikę autogradu w punkcie czystym.
- Bootstrap różnicy MSE TC − null: 4 999 (jak HB1/HB2). Selftest obejmuje gałęzie werdyktu HB3 (ODPORNA / TYLKO CZĘŚCIOWO / BRAK), p-rangi, cos² i LW.
- Wznowienie po przerwaniu zmienia losowania nulli (rng nie jest odtwarzany per dawka) — dopuszczalne, odnotować w raporcie, jeśli wystąpi.

# Niezależna recenzja artykułu B v30

28 listopada 2026. **Pierwsza ocena: do korekty dwóch stwierdzeń w metodach i dodatku.** Wyniki tabel FIT i TEST odpowiadają zapisom. Najmocniejszy wspólny wniosek dotyczy przewagi IG4 nad transkoderem przy pełnej podmianie w trzech zakwalifikowanych przypadkach. Kierunek porównania transkodera z Taylorem przy tej samej dawce zależy od przypadku.

## Uwagi do pierwszej wersji

1. **Średnia waga, §2.1.** Stwierdzenie o zbieżności IG do natywnej delty wymaga doprecyzowania. Całka jakobianu gładkiej lokalnej funkcji w granicy odtwarza różnicę tej funkcji na końcach odcinka. Większe Gemmy mają lokalną funkcję obliczaną w FP32 i osobną referencję z pełnego modelu BF16. Podanie zaokrąglonego kroku do obu funkcji nie gwarantuje zgodności ich delt. Zalecam wyraźnie przypisać zbieżność do funkcji różniczkowanej, z podaniem docelowej precyzji w rozszerzeniu. [Kod predykcji i referencji](../../analysis/B_large_gemma_plan/gpu_campaign_test.py) · [Aneks numeryczny](../../analysis/B_large_gemma_plan/GPU_BF16_ANEKS_20261128.md)
2. **Średnia waga, dodatek o chronologii.** Tekst poprawnie opisuje, które wcześniejsze wyniki znano podczas późniejszych etapów FIT. Plan wymagał jednak wspólnego zamrożenia reguł doboru i raportowania przed poznaniem wyniku 4B. Dostępne artefakty potwierdzają osobne pakiety wykonawcze przed odpowiednimi TEST. Brakuje dowodu pełnego wspólnego zamrożenia przed 4B, a w lokalnym Git także kompletnego przedtestowego taga 27B. Warto powiedzieć to wprost. [Plan 27B](../../analysis/B_large_gemma_plan/PLAN_27B.md) · [Recenzja TEST 27B](../../runs/GEMMA27B_RUNPOD_20261128/RECENZJA_TEST.md)
3. **Drobne uściślenia.** Ograniczyć ogólne zdanie o wszystkich licznikach zwycięstw do liczników głównych, gdyż §3 podaje również 14/14 i 9/14 poniżej bramki. W pilocie przy dawce .05 sprawdzono niezerowe *zmiany* natywnego marginesu. W dodatku A określenie „both Gemma-3 checkpoints” dotyczy dwóch małych checkpointów. Wielkość absolutnego względnego RMS Taylora przy małej dawce (.285, .621 i .830) pomoże odczytać znaczenie przewagi nad transkoderem.

## Niezależne sprawdzenia

Bez wywołań modeli odtworzyłem cztery wiersze z 128 zapisanych ośmiorek rekordów. W każdym wierszu sprawdziłem 256 różnych identyfikatorów, poprawność, medianę bezwzględnej natywnej zmiany, sparowane różnice RMS i ich przedziały. Własne grupowanie zachowuje cały blok leksykalny, a bootstrap losuje 4 999 razy z ziarnem 20261127. Wszystkie 12 kontrastów i wszystkie 24 końce przedziałów zgadzają się z zapisanymi wynikami w granicy 10⁻¹². [Dane 4B](../../runs/GEMMA4B_RUNPOD_DEV_20261128/campaign/test_evidence/campaign) · [Dane 12B](../../runs/GEMMA12B_RUNPOD_TEST_20261128/campaign/test_sva_31) · [Dane 27B](../../runs/GEMMA27B_RUNPOD_20261128/campaign/test_capital_40)

| Komórka | Bloki | Poprawne / 256 | Mediana TEST | H1 | H2 | H3 | TC/IG4 przy dawce 1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4B capital L22, poza licznikiem | 64 | 256 | .41215 | −.24725 | −.64090 | −.26004 | 4.90 |
| 4B SVA L22 | 32 | 249 | .72225 | −.66470 | +.08167 | −.34053 | 26.40 |
| 12B SVA L31 | 32 | 252 | .73946 | −1.05953 | −.38060 | −.36902 | 17.37 |
| 27B capital L40 | 64 | 256 | .53027 | −.24542 | −.81988 | −.16640 | 6.69 |

Porównałem wszystkie 22 mediany FIT, mapowanie warstw, poprawność i konwencje FVU ze zbiorczymi kwitami FIT. Manifest potwierdza wcześniejszą ekspozycję dla 27/32 bloków TEST SVA i 5/64 capital, a także 26 krajów i 52 teksty odbiorcy w capital. W dziennikach naliczyłem odpowiednio 3456, 1728 i 1728 wywołań. Użycie jednej komórki na checkpoint, identycznych promptów SVA i odmiennego odczytu 27B uzasadnia opis przypadku na każdym checkpoincie. [FIT 4B](../../runs/GEMMA4B_RUNPOD_DEV_20261128/campaign/fit.json) · [FIT 12B](../../runs/GEMMA12B_RUNPOD_FIT_20261128/fit.json) · [FIT 27B](../../runs/GEMMA27B_RUNPOD_20261128/campaign/fit.json) · [Audyt ekspozycji](../../analysis/B_large_gemma_plan/gpu_data_audit.json)

W pierwszej 31-stronicowej odbitce sprawdziłem wyrenderowane tabele 4 i 19. Znaki przedziałów są czytelne, a symbol wiersza wyłączonego z licznika ma wyjaśnienie w podpisie. Brak markerów „??”, nierozwiązanych cytowań i odsyłaczy oraz ostrzeżeń o przekroczeniu szerokości. Poprzednia macierz i replikacja zachowują oddzielne mianowniki i nierozstrzygający werdykt na podstawie ścisłego kryterium. Pozostała atrybucja dla Li i sprostowany opis Guo oraz rozróżnienia względem Duana, AxBench i MIB. [Tekst główny](main.tex) · [Poprzednia recenzja bibliograficzna](RECENZJA_ASTRA_B_NOWE_PRACE.md)

## Werdykt po korekcie

**Akceptuję poprawiony artykuł B v30 oraz jego 32-stronicowy PDF do przekazania użytkownikowi. Wszystkie zgłoszone uwagi zostały rozwiązane.** W §2.1 na s. 4 dokładna całka dotyczy lokalnej funkcji FP32, a referencja pochodzi z natywnej interwencji BF16. Na s. 32 autor ujawnił wymagany wspólny termin zamrożenia, rzeczywisty zakres dowodów przed poszczególnymi TEST oraz niezweryfikowany wspólny zapis i tag 27B. Na stronach 9, 13, 17 i 32 sprawdziłem również wartości RMS Taylora przy małej dawce, zakres liczników, ograniczenie procedury historycznej do dwóch małych Gemm i zapis o niezerowych zmianach marginesu we wszystkich próbkach pilota. [Metody i ograniczenia](main.tex) · [Wyniki](larger_gemma.tex) · [Historia i precyzja](larger_gemma_appendix.tex) · [Poprzednie checkpointy](appendix.tex)

Porównałem pięć plików źródłowych z kopiami użytymi w końcowej kompilacji. Ponownie obejrzałem wyrenderowane tabele 4 (s. 9) i 19 (s. 32). Obie mieszczą się na stronie, przedziały dają się przypisać do właściwych wierszy, a pogrubienie w tabeli FIT wyróżnia wybrane warstwy. Wszystkie 28 cytowanych wpisów bibliograficznych i 100 wewnętrznych odsyłaczy PDF ma rozwiązane cele. Logi LaTeX i BibTeX są wolne od ostrzeżeń. Na s. 14 pozostaje wcześniejsza zapowiedź publicznego repozytorium z miejscem na adres do uzupełnienia przy publikacji.

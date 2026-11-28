# Niezależna recenzja przygotowania Gemmy 3 27B

28 listopada 2026. Przegląd plików, metadanych i manifestów. DEV oraz FIT mogą być kontynuowane. Podpis uruchomienia TEST wymaga rzeczywistych wyników FIT, pilota wszystkich wybranych komórek i sprawdzenia snapshotu na hoście.

| Kontrola | Ustalenie |
|---|---|
| Warstwy i wybór | Capital 40 → 31, pronoun 53 → 40, SVA 31 → 40, IOI 53 → 31. Kod wybiera najwyżej jedną warstwę na rodzinę według FVU ≤0,50, dokładności ≥0,80 i mediany bezwzględnej zmiany ≥0,5 logita przy dawce 1. Rezerwa ma ustaloną kolejność. Po FIT lista jest związana hashem kwitu. |
| Dane | Każda rodzina ma 128 rekordów FIT i 256 TEST. Capital i pronoun mają po 4 rekordy w bloku, SVA i IOI po 8. Brak wspólnych ID, bloków, kluczy leksykalnych i promptów między FIT i TEST w obrębie rodziny, także po złączeniu odbiorców z dawcami. Oba manifesty zgadzają się bajt w bajt z kwitami 4B i 12B. Historyczna ekspozycja w TEST to 5/64 bloków capital, 27/32 SVA i zero oznaczonych dla pronoun i IOI. |
| Aktywa i pomiar | Baza ma 12 shardów i 54 864 980 440 B. Trzy plain JumpReLU po 704 796 032 B dają łącznie z bazą 56 979 368 536 B. Konfiguracje podają pre- i post-FFN RMSNorm na każdej właściwej warstwie oraz 16 384 cech. Kod sprawdza SHA shardów, wag i konfiguracji transkodera, a w pomiarach wykorzystuje pełny model z jednym TC oraz lokalną kopią MLP z normą w FP32. |
| Licznik i wznowienie | Dla każdej komórki pilot ma 128 przebiegów ridge FIT i 150 pomiarowych. Zimny TEST ma 128 przebiegów ridge FIT i 32 × 50 = 1600 pomiarowych. Zapis partii porównuje tożsamość i porządek rekordów. Cache ridge sprawdza hash i tożsamość przed bezpiecznym odczytem. Kwit TEST rejestruje zimny budżet obok faktycznie wykonanych przebiegów. |
| Odczyt i analiza | Przy każdej dawce kod porównuje natywną podmianę z odtworzeniem przechwyconego wyjścia. Przy dawce 0,05 zapisuje różnice zaokrąglenia wejścia oraz lokalnego FP32 względem natywnego BF16. H1–H3 są obliczane przedziałami z 4999 sparowanych prób bootstrapu blokowego. |

[Plan 27B](../../analysis/B_large_gemma_plan/PLAN_27B.md) · [Runner](../../analysis/B_large_gemma_plan/gpu_campaign_27b.py) · [Kontrakt](../../analysis/B_large_gemma_plan/gpu_admit_27b.py) · [Generator predykcji](../../analysis/B_large_gemma_plan/gpu_campaign_test.py) · [Manifesty i historia](../../analysis/B_large_gemma_plan/gpu_data_audit.json).

Lokalnie przeszły syntetyczny wybór zapasowej L40 dla SVA, odrzucenie niewłaściwego SHA kwitu, przerwanie i odtworzenie zapisu partii oraz pięć testów kanonicznej bramki. Testy bramki objęły poprawny start po akceptacji, brak akceptacji, zmianę środowiska potomnego, kontrolę plików manifestu i podwójną lub przekraczającą budżet operację. Nie wykonywano własnej inferencji GPU. [Testy bramki](../../research_checks/tests.py).

## Do sprawdzenia na hoście przed TEST

- Pilot bierze trzy najdłuższe partie FIT według liczby tokenów. Należy potwierdzić maksymalne długości TEST na rzeczywistym tokenizerze przed użyciem szacunku jako pokrycia najdłuższej sekwencji. Maksimum znakowe TEST przewyższa FIT dla pronoun, SVA i IOI. Znaki same nie ustalają wyniku tokenizacji. W raporcie kosztów trzeba ująć staging i weryfikację snapshotu osobno od szacunku pracy modelu. Bramka ETA to 6 h, a limit uruchomienia to 4 h.
- FIT i pilot wiążą manifest, kod, rewizje, a na wejściu badania weryfikują shardy i TC. Kontrakt TEST zabezpiecza dodatkowo bieżące bajty tokenizera, indeksu i konfiguracji modelu. Przed recenzją snapshotu należy potwierdzić ciągłość tych dodatkowych plików z przypiętym stagingiem użytym na FIT, bez przepisywania jego kwitów.
- Właściwy odbiór powinien sprawdzić rzeczywisty licznik pilota, odczyt małej dawki, tolerancję odtworzenia, zużycie VRAM oraz wybrane warstwy. Interpretacja porównawcza dotyczy konkretnych checkpointów na wspólnych danych. Wyniki 4B i 12B były znane przed uruchomieniem 27B. Wynik z 0–1 komórek ma zakres wykonalności lub opisowy.

[Przygotowanie aktywów](../../analysis/B_large_gemma_plan/large_gpu_dev/prepare27.py) · [Instrukcja RunPod](../../analysis/B_large_gemma_plan/RUNPOD_27B.md) · [Wspólny protokół](../../analysis/B_large_gemma_plan/PREREG_DRAFT.md).

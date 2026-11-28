# Niezależna recenzja DEV Gemmy 3 27B

28 listopada 2026. Akceptuję zapis pomiaru technicznego i werdykt `DEV_SIGNAL_GATE_FAILED`. W ośmiu promptach SVA z czterech par technicznych na L31 wszystkie bazowe odczyty miały poprawny znak, a wszystkie zmiany przy obu dawkach były niezerowe. Przy pełnej dawce największa bezwzględna zmiana wyniosła 0,41296 logita, poniżej progu 0,5. [Surowe marginesy](gpu_smoke_result.json) · [Wspólny protokół](../../analysis/B_large_gemma_plan/PREREG_DRAFT.md).

| Dawka | Niezerowe zmiany | Mediana bezwzględnej zmiany | Dolna mediana użyta w DEV | Maksymalna różnica względem odtworzenia |
|---|---:|---:|---:|---:|
| 0,05 | 8/8 | 0,011030 | 0,007261 | 0 |
| 1 | 8/8 | 0,134735 | 0,131844 | 0 |

Przeliczyłem wartości z par bazowego i interwencyjnego marginesu oraz osobno porównałem marginesy odtworzone przez wstrzyknięcie dokładnej delty. Kod DEV używa `torch.median`, czyli przy ośmiu elementach wybiera dolną z wartości środkowych. Średnia dwóch środkowych, podana w kolumnie mediana, daje ten sam werdykt. Dla podmiany na wartość bazową kwit podaje maksymalną zmianę zero. Konwencja z gain uzyskała FVU 0,38355, a bez gain 35,1034 na 50 tokenach zwykłego tekstu. FVU i sham są wartościami zapisanymi przez runner. Surowe aktywacje i marginesy sham nie wchodzą do kwitu. [Runner DEV](../../analysis/B_large_gemma_plan/large_gpu_dev/smoke.py) · [Kwit](gpu_smoke_result.json).

Rewizje modelu i transkodera dla L31 zgadzają się z przypiętymi metadanymi. Kod przed załadowaniem sprawdza wielkość i SHA-256 12 shardów oraz pliku transkodera i SHA-256 jego konfiguracji. Na A100 PCIe przeliczono model BF16 z odczytem marginesu FP32. Zapisana szczytowa rezerwacja CUDA to 53,74 GiB, a czas ładowania po weryfikacji plików to 89,18 s. Dziennik zawiera koniec pomiarów DEV i wywołanie FIT po ich ukończeniu. [Metadane modelu](../../analysis/B_large_gemma_plan/hf_metadata.json) · [Metadane transkodera](../../analysis/B_large_gemma_plan/atlas_12b_27b_metadata.json) · [Dziennik](dev.log).

Wynik opisuje sygnał jednej warstwy w technicznym zbiorze ośmiu promptów. Pełny FIT ocenia 128 rekordów na rodzinę i podejmuje decyzję dla zaplanowanych głównych warstw i rezerw przy ustalonych progach. Wynik DEV nie kwalifikuje ani nie wyklucza komórki na TEST. [Plan 27B](../../analysis/B_large_gemma_plan/PLAN_27B.md).

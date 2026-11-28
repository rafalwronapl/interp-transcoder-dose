# Gemma 3 4B na lokalnym laptopie — pilot techniczny

Wybrany wariant to lokalny CPU. Adapter FP32 używa wyłącznie tekstowego dekodera, ładuje po jednej warstwie i odbiera ją po przejściu. Reużywa oryginalną pętlę Gemma 3 z jej kolejnością okien, pozycjami i maskami. Indeks kieruje do shardów `safetensors`. Z embeddingu i wspólnej głowy logitów są czytane potrzebne wiersze. Bufory mapowania pliku, aktywacje, kopia lokalnego MLP i opcjonalny TC są dodatkowymi kosztami RAM. Raport rozróżnia wielkość największej warstwy i szczyt resident working set Windows.

## Dziś

```powershell
python -B analysis/B_large_gemma_plan/preflight_metadata.py
python -B analysis/B_large_gemma_plan/local_dev.py --selftest
```

Pierwsza komenda sprawdza przypięte metadane i pojemność dysku. Druga porównuje trzywarstwową syntetyczną Gemmę z pełnym modelem referencyjnym, w tym wiersze z różnym paddingiem, parowy odczyt, podmianę pre-FFN, dokładną deltę post-FFN, JVP, niepoprawny patch i zwolnienie warstwy po wyjątku. Nie używa checkpointu 4B, połączenia z HF ani danych testowych.

## Po udostępnieniu miejsca i okna wykonawczego

1. Po zwolnieniu miejsca przez C potwierdzić co najmniej 20 GB wolnego na wybranym wolumenie przed pobieraniem. Stagować przypięty checkpoint i tokenizer w jednym katalogu, bez dodatkowej pełnej kopii i bez plików przykładowych Scope. TC L17 plain to osobny plik opcjonalny dla DEV. Porównać pobrane wagi z SHA-256 LFS w `hf_metadata.json`. Nie wykonywać transferu ani natywnego forwardu równolegle z ORZ.
2. Po osobnej bramce wykonawczej uruchomić techniczny DEV: dwa ręcznie dobrane prompty SVA w L17, jeden wątek modelowy, dwa wątki Torch i priorytet poniżej normalnego. DEV sprawdza przyłączenie hooków, tokenizację, sham, czułość i równoważność podmiany. Tryb opcjonalny z `--tc <params.safetensors>` dołącza pomiar kosztu TC. TC w raporcie DEV nosi etykietę `tc_unvalidated` do bramki FVU.

```powershell
python -B analysis/B_large_gemma_plan/local_dev.py --model-dir models/gemma-3-4b-pt --threads 2 --out analysis/B_large_gemma_plan/dev_local.json
```

3. Z danych faz oszacować czas jednostek w tych samych ustawieniach. Sumować koszt jednorazowego setupu oraz czasy ładowania, forwardów, przewidywań i FIT pomnożone przez rzeczywistą liczbę odpowiadających im jednostek. Nie skalować całego DEV liniowo liczbą bloków. DEV wykonuje mały pomiar czasu dla dwóch dawek, w tym lokalnie dla IG8 i HVP2. Do roli miarodajnego pilota potrzebna jest jednostka w docelowym batchu i zakresie metod, osobny pomiar FIT ridge, a przy dłuższym biegu obowiązuje `tools/pilot_gate.py`.

DEV jest uruchamialnym kodem technicznym po przygotowaniu lokalnych plików. Kampanii B nadal potrzeba niezależnie zrecenzowanych progów zgodności, pełnego sprawdzenia TC/FVU, świeżych i zamrożonych FIT/TEST, ridge, odczytu IG8/HVP2, zapisu i wznowienia po jednostce oraz autoryzowanego launchera. Projekt 12B/27B pozostaje odrębnym wariantem.

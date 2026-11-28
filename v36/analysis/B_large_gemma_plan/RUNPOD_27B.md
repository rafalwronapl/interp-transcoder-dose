# Gemma 3 27B na RunPodzie

Kampania używa planu warstw 27B, przypiętych rewizji bazy i Scope 2, wspólnego manifestu 4B/12B i progów FIT oraz TEST z artykułu B. Warstwa rezerwowa jest dostępna wyłącznie w FIT po odpadnięciu głównej. Siedem metod i sześć dawek pozostają wspólne. Porównanie z 4B i 12B dotyczy konkretnych checkpointów. W momencie uruchomienia były już znane wyniki obu mniejszych rozszerzeń. Wspólny manifest i wcześniejsze użycie części bloków ograniczają niezależność porównania. [Plan 27B](PLAN_27B.md) · [Audyt manifestu](gpu_data_audit.json).

Jedna karta A100 PCIe lub SXM 80 GB, około 117 GB RAM i zapisywalny wolumin `/workspace` o zalecanej pojemności 100 GB. Przypięte wagi i trzy transkodery zajmują około 57 GB. Sprawdzić rzeczywisty zapis i limit woluminu. W 12B pusty na pozór `/workspace` odrzucał zapis, więc samo `df` jest niewystarczające.

## Etapy

Z katalogu `/workspace/B27`, zawierającego `analysis/B_large_gemma_plan`, ustawić spójny tryb startu Pythona w procesie nadrzędnym i potomnym. Uruchomiony pod ma PyTorch `2.4.1+cu124`, Transformers `4.53.3`, Accelerate `1.9.0`, Safetensors `0.5.3` i `huggingface_hub` `0.33.4`. Dostęp do przypiętych wag HF jest potrzebny podczas pobierania.

```bash
export PYTHONPATH="$PWD/analysis/B_large_gemma_plan" PYTHONUTF8=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0
python analysis/B_large_gemma_plan/large_gpu_dev/prepare27.py .
export HF_HUB_OFFLINE=1
timeout 15m python analysis/B_large_gemma_plan/large_gpu_dev/smoke.py . 27
timeout 25m python -m analysis.B_large_gemma_plan.gpu_campaign_27b . fit
timeout 30m python -m analysis.B_large_gemma_plan.gpu_campaign_27b . pilot
```

DEV mierzy osiem przykładów technicznych na L31. O kwalifikacji warstw do porównania decyduje następnie pełny FIT na 128 rekordach każdego zadania. Pilot dla każdej wybranej pary dopasowuje ridge na FIT i mierzy wszystkie metody w trzech najdłuższych partiach FIT. Raport zawiera koszt, szczyt pamięci, odchylenia BF16 i licznik rzeczywistych wywołań. Brak komórek FIT, brak małego sygnału i ETA powyżej 6 h blokują otwarcie TEST.

Po zaliczonym pilocie do pakietu trafia wspólny manifest TEST. Sprawdzenie samego tokenizera potwierdza odpowiedzi jednokrokowe i porównuje najdłuższe wejścia z FIT. Szacunek czasu uwzględnia najwolniejszą partię pilota i konserwatywną korektę dla dłuższych wejść TEST. Konfiguracja i tokenizer muszą zgadzać się z przypiętą rewizją HF. Zapisany kontrakt i snapshot podlegają recenzji na podstawie plików z faktycznego hosta.

```bash
python -m analysis.B_large_gemma_plan.gpu_admit_27b
python -m research_checks snapshot admission_27b/contract.json --phase pre_run --out admission_27b/snapshot.json
timeout --kill-after=10s 4h python -m research_checks launch --snapshot admission_27b/snapshot.json --review admission_27b/review.json
```

Każda wybrana komórka ma 256 rekordów TEST, 128 wywołań ridge FIT i 1600 natywnych wywołań TEST. Zapis partii i ridge umożliwia wznowienie na tym samym snapshocie. Przed zamknięciem poda skopiować lokalnie `campaign/`, `admission_27b/`, `operations/`, kwity DEV i dzienniki. Pomiar GPU pozostaje do wykonania na docelowej karcie.

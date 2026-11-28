# Gemma 12B / 27B GPU DEV

Jedna komórka techniczna SVA, 8 przykładów diagnostycznych, warstwa 24 dla 12B lub 31 dla 27B. DEV mierzy ładowanie, FVU, sham, odtworzenie natywnego wyniku, odczyt TC i dawki 0,05/1. Nie otwiera FIT ani TEST. Przygotowanie korzysta z zamrożonych metadanych w katalogu nadrzędnym. Używać oddzielnego pustego katalogu wyników dla każdej próby i wersji modelu. Host musi mieć dostęp do przypiętego repozytorium Gemmy na HF.

Na hoście z Pythonem 3.11+, działającym Torch CUDA BF16, Transformers z Gemma3, Accelerate, safetensors i huggingface_hub, z katalogu tego pliku:

```sh
python prepare.py /workspace/B12-dev 12
timeout 3h python smoke.py /workspace/B12-dev 12
```

Dla 27B po 12B użyć osobnego katalogu /workspace/B27-dev, argumentu 27 i limitu 4h. Limity obejmują maksymalny budżet pomiarowy z planów, a nie oszacowanie czasu jednej partii. Po przerwaniu sprawdzić status i czas przed ponowieniem. Przy odczycie wyniku wymagać zakończenia procesu oraz statusu DEV_DONE w gpu_smoke_result.json. Wynik FVU_OVER lub DEV_SIGNAL_GATE_FAILED zapisuje ograniczenie tej komórki. Odrębny pełny pilot czterech zadań wymaga m.in. dołączenia FIT ridge, pomiarów JVP/HVP, najdłuższej sekwencji, małej dawki po zaokrągleniu i sprawdzenia wznowienia przed otwarciem TEST. Plany przewidują zatrzymanie przed pełnym etapem dla ETA powyżej 4,5 h (12B) i 6 h (27B). Wykonanie na docelowym GPU i recenzja runnerów pozostają otwarte.

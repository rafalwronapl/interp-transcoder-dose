# Polecenie dla Astry: plan pilota B na większej Gemmie 3 (pod TMLR), 27.11.2026

## Decyzja C (26.11)
Atakujemy wyższe Gemmy, żeby B odpowiadało na zarzut „tylko małe modele” i mogło iść od razu na poziomie TMLR (+~tydzień). Gemma Scope 2 (DeepMind, 19.12.2025) ma transkodery dla wszystkich rozmiarów Gemma 3 (270M–27B). B już używa `gemma-scope-2-270m-pt` i `gemma-scope-2-1b-pt` (`models/gemma_scope/`), więc pipeline jest ten sam.

## Zadanie (tylko projekt — bez pobierania dużych wag i bez uruchamiania)
1. **Sprawdź dostępność:** na HF repozytoria Gemma Scope 2 dla Gemma 3 4B / 12B / 27B (pt): które warstwy mają transkodery (plain / skip / CLT), szerokości, format, rozmiar plików; licencja i bramka dostępu do wag Gemma 3. Zapisz rewizje (commit hash).
2. **Wybór modelu i komórek:** zaproponuj 1 model (rekomendacja z uzasadnieniem: 4B na CPU vs 12B/27B na RunPod) i 2–4 komórki (zadanie × warstwa) analogiczne do istniejących (capital, pronoun, SVA, IOI), z bramką natywnego sygnału jak w B (dokładność ≥ .80, mediana |efekt| ≥ .5 przy c=1) ustaloną z góry. Uwaga: w większych modelach efekt jednego MLP może być słabszy — przewidź komórki zapasowe.
3. **Predyktory i dawki jak w B:** zero, Taylor, TC, ridge (FIT/TEST), IG4, IG8, HVP2; dawki 0,05…2; te same miary (względny RMS odczytu), bootstrap blokowy. Hipotezy z góry: H1 Taylor<TC przy c=0,05; H2 TC<Taylor przy c=1; H3 IG4<TC przy c=1 — raport k/n i % z CI, bez arbitralnych progów sukcesu.
4. **Kod:** co zmienić w istniejących skryptach (`analysis/B_wide2_20261125/`, `analysis/B_natcmp17_20261126/natcmp17.py`) — ładowanie modelu bf16, adapter transkodera Gemma Scope 2 dla nowego rozmiaru, pamięć; czy potrzebny aneks do protokołu B (bf16 zamiast fp32, GPU).
5. **Koszt:** szacunek czasu i RAM/VRAM; dla RunPod typ karty (np. RTX 4090 24 GB / A6000 48 GB / A100 80 GB) i koszt w USD. RunPod tylko za zgodą C.
6. **Co wynik znaczy dla B:** jak dopisać (sekcja/rozszerzenie, tabela), co jeśli bramka sygnału odrzuci większość komórek.

## Wynik
`analysis/B_large_gemma_plan/PLAN.md`, `PREREG_DRAFT.md`, `DOSTEPNOSC_GEMMA_SCOPE2.md`. Nic nie uruchamiać poza lekkim sprawdzeniem metadanych HF.

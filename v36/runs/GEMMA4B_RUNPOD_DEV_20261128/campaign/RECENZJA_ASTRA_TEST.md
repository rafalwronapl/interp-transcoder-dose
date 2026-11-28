# Recenzja Astry — Gemma 4B TEST, 28 listopada 2026

Akceptuję wynik pomiaru dla artykułu B. Z 64 paczek po osiem przykładów odtworzyłem względny RMS wszystkich siedmiu metod przy sześciu dawkach, kwalifikację obu komórek oraz trzy parowane kontrasty z przedziałami z 4999 losowań bloków na komórkę. Wyniki są zgodne z test.json. Dziennik zawiera 3456 wpisów, zgodnie z sumą 3200 wywołań TEST i 256 dla ridge. Recenzja korzystała z zapisanych wyników, bez ponownego wykonania modelu.

Stosując PREREG_DRAFT.md, aneks GPU_BF16_ANEKS_20261128.md i progi z gpu_campaign.py (poprawność ≥0,80 i mediana bezwzględnego przesunięcia przy pełnej dawce ≥0,5 logita), otrzymuję jedną kwalifikującą się komórkę. SVA L22 ma 249/256 poprawnych przykładów z 32 bloków i medianę 0,7223. Capital L22 ma 256/256 z 64 bloków i medianę 0,4122, więc pozostaje wyłącznie opisowe.

| SVA L22 | Różnica względnego RMS | 95% przedział blokowy | Kierunek |
|---|---:|---|---|
| H1, Taylor − TC, dawka 0,05 | −0,6647 | [−0,7565; −0,5906] | zgodny |
| H2, TC − Taylor, dawka 1 | +0,0817 | [+0,0389; +0,1229] | przeciwny |
| H3, IG4 − TC, dawka 1 | −0,3405 | [−0,3691; −0,3114] | zgodny |

Przy pełnej dawce RMS IG4 wyniósł 0,0134 wobec 0,3539 dla TC. Zakres obejmuje konkretną interwencję, jeden zakwalifikowany odczyt i warstwę 22 w Gemmie 4B. Aneks ujawnia historyczne użycie części bloków. Precyzja różnicy wewnątrz SVA nie wyznacza częstości przewagi w innych zadaniach, warstwach ani modelach.

Dane i kod: test_evidence/campaign/test_{capital,sva}_22, test_evidence/campaign/test_native_calls.jsonl, test.json oraz analysis/B_large_gemma_plan/gpu_campaign_test.py.

# Gemma 4B L22 SVA — niezależna recenzja kontroli FP32/BF16

28 listopada 2026. Zatwierdzam wynik dla dawki 0,05 na 256 historycznych rekordach z 32 bloków. Wszystkie natywne zmiany marginesu odtworzyły wcześniejszy wynik dokładnie (maksymalna różnica 0 przy tolerancji 0,00001). Sprawdziłem skróty 32 jednostek i wyniku końcowego oraz zgodność zapisanych predykcji po identyfikatorach. Dziennik rejestruje 128 wywołań w 32 kolejnych partiach po cztery. Kolejka zakończyła zadanie kodem 0. Worker zmierzył 42,80 s oraz 9,27 GiB szczytowej zarezerwowanej pamięci GPU.

| Predyktor | Błąd RMS marginesu | Błąd względem RMS celu | 95% CI różnicy RMS metody minus exact32, w logitach |
|---|---:|---:|---:|
| Dokładna lokalna delta FP32 | 0,017529 | 0,27362 | 0 |
| IG4 | 0,017804 | 0,27790 | [−0,000476; 0,001048] |
| IG8 | 0,017776 | 0,27747 | [−0,000491; 0,001111] |
| Taylor | 0,018236 | 0,28466 | [−0,001238; 0,002776] |
| TC | 0,060819 | 0,94936 | [0,036904; 0,050635] |

Natywny sygnał RMS wyniósł 0,064064. Przeliczyłem RMS z surowych rekordów i przedziały z 4999 wspólnych losowań całych bloków. Przy dokładnej lokalnej delcie FP32 podanej w tym samym miejscu do natywnego downstream BF16 pozostaje błąd odczytu o wielkości zbliżonej do błędu IG4 i IG8. W tej konfiguracji sama rozbieżność realizacji lokalnej gałęzi i reiniekcji wystarcza więc do uzyskania błędu tej skali. Sparowane przedziały dla IG i Taylora obejmują zero. Ocena równoważności wymagałaby z góry określonego marginesu.

Na poszczególnych rekordach zmiana predykcji po zastąpieniu IG4, IG8 lub Taylora przez exact32 ma RMS odpowiednio 0,00838, 0,00769 i 0,01660. Zwłaszcza dla Taylora bliskość zagregowanych błędów współistnieje z wyraźną zmianą predykcji. Reszty mogą się wzmacniać lub znosić. Wynik nie wyznacza procentowego udziału precyzji w błędzie, dolnej granicy błędu ani wniosku dla 12B i 27B. Lokalna kopia FP32 używa przekonwertowanych wag modelu BF16. Porównanie obejmuje też zaokrąglenie przy podstawieniu do natywnego downstream.

[Wynik i skróty jednostek](runs/GEMMA4_EXACT32/result.json) · [Dziennik wywołań](runs/GEMMA4_EXACT32/forward_calls.jsonl) · [Kwit kolejki](gemma4_exact32.queue.json)

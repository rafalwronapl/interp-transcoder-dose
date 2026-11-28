# Dwie kontrole po recenzji B v31

## Duże Gemmy. Dokładna delta lokalna FP32 i natywny downstream

Pierwszy pomiar obejmuje dawkę 0,05 w 4B SVA, 12B SVA i 27B capitals. Używa tych samych 256 rekordów dla każdej komórki, tych samych warstw i wejścia z krokiem po zaokrągleniu BF16. Przy każdym rekordzie rejestruje margines bazowy, margines natywnej interwencji BF16 oraz margines po podstawieniu `y_clean_native + f32(z_patch) − f32(z_clean)` w tym samym miejscu co poprzednie predyktory. Sprawdza zgodność odtworzonego celu z historycznym TEST i wiąże stare predykcje Taylor i IG po identyfikatorze rekordu. Porównuje odczyt exact32 osobno z natywnym celem i z predykcjami. Raportuje bezwzględny i względny RMS oraz sparowane różnice po tych samych blokach. Różnice odczytu można odejmować rekord po rekordzie. RMS z tych różnic nie sumują się do całkowitego błędu.

Najkrótsza implementacja używa `Engine.base`, `Engine.local` i `Engine.forward` z poprzedniej kampanii. Cztery pełne wywołania na partię dają maksymalnie 128 wywołań na komórkę przy partiach ośmiu rekordów. Reprodukcja celu jest czwartym wywołaniem. Nie ma ponownego FIT ridge. Pilota należy wykonać na oddzielnych danych rozwojowych. Na 4090 można zacząć od 4B. Dla 12B i 27B punktem odniesienia są odpowiednio A6000 48 GB i A100 80 GB z poprzednich biegów. Zakres 2–5 minut na komórkę po przygotowaniu środowiska i wag jest szacunkiem. Na docelowej karcie trzeba go sprawdzić.

## Gemma 270M. Ścieżka interwencji względem RMSNorm

W komórce L15 pronoun porównać odcinek w wejściu po normie z wejściem otrzymanym po interpolacji rzeczywistych residuali odbiorcy i dawcy przed normą. Obie ścieżki muszą mieć identyczne końce i korzystać z tego samego publicznego TC z jego właściwą konwencją gain. Przy dawkach pośrednich każda ma własną natywną deltę i margines. Taylor używa stycznej właściwej ścieżce w punkcie czystym. Porównanie dotyczy dawki 0,05, 0,5 i 1. Przy pełnym patchu skończone delty TC i natywna mają być wspólne obu ścieżkom, podczas gdy aproksymacje lokalne mogą dać różne wyniki. Zmiany norm i kąty podajemy po usunięciu gain. Wielkość własnego kroku i natywnego efektu podajemy dla obu ścieżek obok błędów Taylor i TC.

W pierwszej małej partii trzeba sprawdzić hook przed normą, zgodność końców, zgodność przy dawce zero, działanie gain oraz rzeczywistą styczną przez pochodną kierunkową. Następnie mierzymy czas i RAM na laptopie. Wynik opisuje wrażliwość na ścieżkę w jednej uprzednio wybranej komórce. Ponowne użycie jej istniejących rekordów stanowi diagnostykę mechanizmu. Potwierdzenie na nowych blokach wymagałoby oddzielnego zamrożenia.

Na tym etapie oba pomiary mają projekt po ocenie Astry. Uruchomienia i czasy nie zostały jeszcze sprawdzone.

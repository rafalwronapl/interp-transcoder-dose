# Gemma 27B — recenzja kontroli exact32

**Werdykt: pomiar ukończony, wynik zweryfikowany.** W zadaniu stolic, na warstwie 40 przy dawce 0,05, dokładna lokalna różnica FP32 podana do natywnej dalszej sieci BF16 dała względny RMS błędu 0,935. W tej komórce Taylor osiągnął mniejszy błąd, a transkoder większy. W obu porównaniach sparowane przedziały różnic względem exact32 wykluczają zero.

| Predyktor | Bezwzględny RMS | Względny RMS | Sparowany przedział 95% różnicy bezwzględnego RMS względem exact32 |
|---|---:|---:|---|
| exact32 | 0,044865 | 0,934736 | punkt odniesienia |
| Taylor | 0,039849 | 0,830234 | [−0,009862, −0,000291] |
| IG4 | 0,045032 | 0,938228 | [−0,002830, +0,003255] |
| IG8 | 0,046041 | 0,959243 | [−0,001877, +0,004235] |
| Transkoder | 0,051628 | 1,075651 | [+0,002002, +0,011779] |

RMS natywnego sygnału wynosi 0,047997. Wysoki błąd exact32 pokazuje, że wykonanie lokalnej zmiany w FP32 i jej ponowne wstawienie może istotnie zmienić odczyt względem interwencji BF16. Błąd exact32 wraz z różnicą prognoz Taylora i exact32 może częściowo się znosić w poszczególnych rekordach. Proporcji zagregowanych błędów RMS nie można interpretować jako udziału samej precyzji w błędzie Taylora.

Sprawdziłem lokalne skróty migawki, recenzji i kwitu ukończenia, integralność i tożsamość wszystkich 32 partii oraz kod wyjścia 0. Dziennik zawiera jedną inwokację i dokładnie 128 wywołań w oczekiwanej kolejności. Wszystkie 256 natywnych zmian odczytu dokładnie odtworzyło historyczny TEST. Przeliczyłem wszystkie miary z rekordów i przedziały na podstawie 4999 sparowanych resampli po 64 parach państw. Pary powtarzają państwa, a 256 rekordów wykorzystuje 52 różne teksty odbiorców. Zakres wyniku obejmuje tę historyczną komórkę i pojedynczą dawkę. Worker raportuje 59,47 s oraz szczyt 53,73 GiB pamięci zarezerwowanej przez CUDA. [Wynik](GEMMA27_EXACT32/result.json) · [Dziennik wywołań](GEMMA27_EXACT32/forward_calls.jsonl)

# Gemma 12B — recenzja wyniku kontroli exact32

**Werdykt: pomiar ukończony, wynik zweryfikowany.** W komórce SVA L31 przy dawce 0,05 dokładna lokalna różnica obliczona w FP32 i wstawiona do natywnego modelu BF16 miała względny RMS błędu odczytu 0,6261. Taylor uzyskał 0,6208, a transkoder 1,6803. Samo zastąpienie linearyzacji obliczeniem obu lokalnych punktów końcowych pozostawia istotny liczbowo błąd względem natywnej interwencji.

| Predyktor | Bezwzględny RMS | Względny RMS | Sparowany przedział 95% dla różnicy bezwzględnych RMS względem exact32 |
|---|---:|---:|---|
| exact32 | 0,018000 | 0,626124 | punkt odniesienia |
| Taylor | 0,017846 | 0,620789 | [−0,002023, +0,001831] |
| IG4 | 0,017017 | 0,591944 | [−0,002102, −0,000012] |
| IG8 | 0,017843 | 0,620656 | [−0,001035, +0,000663] |
| Transkoder | 0,048306 | 1,680322 | [+0,020410, +0,039890] |

RMS natywnego sygnału wynosi 0,028748. Taylor i exact32 mają bliskie zagregowane błędy, chociaż RMS różnicy ich prognoz wynosi 0,017460. Udział błędu linearyzacji w całkowitym błędzie Taylora wymaga uwzględnienia zgodności kierunków obu składowych na poszczególnych rekordach. Porównanie agregatów nie wyznacza tego udziału. Zakres obejmuje jedną historycznie wybraną komórkę, dawkę i definicję odczytu.

Odtworzyłem wszystkie miary i przedziały z 256 rekordów, losując 4999 prób sparowanych po 32 blokach po osiem rekordów. Wszystkie 256 natywnych zmian marginesu dokładnie odtworzyło poprzednie wartości. Sprawdziłem kolejność rekordów, zgodność zapisanych predykcji odniesienia, skróty wszystkich 32 partii, integralność wyniku i kwitu ukończenia, skrót migawki i recenzji oraz kod wyjścia 0. Rejestr zawiera jedną inwokację i 128 kolejnych wywołań, po cztery na partię. Worker raportuje 53,60 s i szczyt 24,59 GiB pamięci zarezerwowanej przez CUDA. Recenzja opiera się na lokalnie skopiowanych zapisach oryginalnego biegu. [Wynik](GEMMA12_EXACT32/result.json) · [Rejestr](GEMMA12_EXACT32/forward_calls.jsonl) · [Kwit kanoniczny](operations/research_launch_1b151dc3b7854954b605fde36bc78b82.json)

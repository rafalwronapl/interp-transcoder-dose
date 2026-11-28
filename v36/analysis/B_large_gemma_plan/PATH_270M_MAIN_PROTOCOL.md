# Gemma 270M. Diagnostyka ścieżki na głównej próbie B

Po zaliczonym DEV mierzymy warstwę 15 i główną mieszaninę szablonów so oraz when. To 256 historycznych bloków imion, po cztery konteksty z zachowaną parą dawca–odbiorca. Wynik jest nowym pomiarem na znanym materiale. Każda ścieżka ma własny natywny odczyt przy dawkach 0,05 i 0,5. Przy dawce 1 końce są wspólne, a Taylor liczy styczną właściwą każdej ścieżce. Raportujemy osobno sygnał, błędy i normy przed gain oraz sparowany po blokach przedział dla różnicy między względnymi przewagami TC.

Każda z 64 partii po 16 kontekstów wykonuje 20 przejść, w tym dwa bazowe. Limit 90 min i rezerwa 2 GiB są sprawdzane przy granicy każdej partii. Szacunek skaluje zmierzony czas 44,12 s z pilota o tym samym rozmiarze partii i z tym samym operatorem. Zależy od długości wejść i stanu laptopa. Zapis części wiąże snapshot i identyfikatory. Reguła TC, wagi MLP i historyczne dane są ustalone przed startem.

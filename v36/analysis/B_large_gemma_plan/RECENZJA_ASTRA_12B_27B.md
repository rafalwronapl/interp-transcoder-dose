# Niezależna recenzja projektu B na Gemmach 12B i 27B, 27 listopada 2026

**Decyzja: projekty zaakceptowane do przygotowania implementacji. Etap pomiarowy czeka na sprawdzenia wykonawcze.** Przegląd obejmował oba plany, wspólną prerejestrację 4B oraz lokalne metadane HF i sześciu transkoderów. Wykonałem statyczną kontrolę projektu i niezależne przeliczenie bajtów. Nie wykonano inferencji ani próby sprzętowej.

| Kontrola | 12B | 27B |
|---|---:|---:|
| Odpowiedniki warstw 4B 17 / 22 / 29 | 24 / 31 / 41 | 31 / 40 / 53 |
| Baza według sumy shardów [B] | 24 374 793 024 | 54 864 980 440 |
| Trzy TC łącznie [B] | 1 510 389 888 | 2 114 388 096 |
| Łącznie [GB dziesiętne] | 25,885 | 56,979 |

Tabele główne i rezerwowe zachowują kolejność pierwowzoru dla wszystkich czterech rodzin. Każda wybrana warstwa ma konfigurację plain JumpReLU 16 384 bez affine connection, L0 katalogowe 60 i zadeklarowane wejście/wyjście na normach pre/post-FFN właściwej warstwy. Metadane identyfikują pliki. Rzeczywiste położenie hooków, dostęp do gated base na hoście i równoważność odczytu wymagają testu.

**Dane i wnioskowanie.** Przyjęcie pełnej prerejestracji 4B zachowuje 128/256 rekordów FIT/TEST na rodzinę, sprawdzenie tokenizacji odpowiedzi przez dopisanie jej do promptu, ostatnią pozycję, maskę i BOS. Manifest ma wykazać rzeczywistą rozłączność FIT/TEST, historię użycia bloków i wspólny zakres dla rozmiarów. Jeżeli inne rozmiary korzystają z tego samego TEST, przed odczytaniem wyniku 4B warto zamrozić także reguły selekcji i raportowania 12B/27B. Z góry zapisać kryterium uruchomienia 27B po 12B lub jawnie oznaczyć zależny od wcześniejszych wyników dobór rozmiarów. W tabeli wspólnej rozróżnić zadania z identyczną względną głębokością od zadań, dla których na jednym rozmiarze użyto rezerwy. Próg dokładności 0,80 i mediany zmiany marginesu 0,5 logita stosować na FIT i ponownie jako kwalifikację TEST bez zastępowania komórki. Raportować także niepowodzenia i zależność między modelami. Wyniki dotyczą określonych par checkpoint–atlas.

**Bramki przed pomiarem.** Zamrozić faktyczne tolerancje sham, niezerowej czułości, równoważności natywnej podmiany i wstrzyknięcia oraz utraty dawki po BF16 na odrębnych technicznych przykładach. Obie konwencje wejścia TC sprawdzić na zwykłym tekście według ustalonego progu centrowanego FVU ≤0,50. Zachować native full forward i porównać z lokalnym FP32 na rzeczywiście zaokrąglonych wejściach dla każdej rodziny użytych warstw. Przed dostępem do TEST potrzebne są działający runner, test awarii i wznowienia, manifest, zamrożone przewidywania oraz niezależny odbiór wykonawczy.

**Koszt.** Mnożenie godzin przez przyjęte stawki daje 0,69–2,76 USD i 4,18–12,54 USD. Widełki opisują scenariusz samej instancji, a dostępność, stawka końcowa, czas setupu, VRAM, RAM i przepustowość czekają na sprawdzenie. Bramka ETA wynosi 4,5 h dla 12B i 6 h dla 27B. Dla 12B przedział 1–4 h kończy się wcześniej niż próg ETA, zatem przy 4,5 h sam czas pomiaru może kosztować 3,105 USD. Budżet całkowity powinien osobno uwzględniać faktyczny płatny czas przygotowania, storage i ewentualne podatki. Pilot ma uwzględnić pełny zestaw powtórnych odczytów, ridge FIT i lokalne pochodne dla najdroższych jednostek. Zgoda na wydatki i decyzja o starcie są odrębne od tej recenzji.

[Plan 12B](PLAN_12B.md) · [Plan 27B](PLAN_27B.md) · [Wspólny protokół](PREREG_DRAFT.md) · [Plan 4B](PLAN.md) · [Metadane HF](hf_metadata.json) · [Wybrane TC](atlas_12b_27b_metadata.json)

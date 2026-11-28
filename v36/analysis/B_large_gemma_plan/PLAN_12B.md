# B na Gemmie 3 12B — plan pilota, 27.11.2026

Status: projekt do niezależnej recenzji. Checkpoint `google/gemma-3-12b-pt` i jednowarstwowy plain JumpReLU Gemma Scope 2 o szerokości 16 384, `l0_medium`. Rewizje, rozmiary i sumy LFS w [metadanych](hf_metadata.json). Używać `transcoder/layer_<L>_width_16k_l0_medium`. Głębokości są odpowiednikami względnych pozycji 4B, ustalonymi przed danymi. Porównanie 4B–12B opisuje te checkpointy i te transkodery. Nie identyfikuje wpływu samego rozmiaru.

| Odczyt | Warstwa główna | Jedyna rezerwa |
|---|---:|---:|
| capital | 31 | 24 |
| pronoun | 41 | 31 |
| SVA | 24 | 31 |
| IOI | 41 | 24 |

Sprawdzono wszystkie trzy przypięte konfiguracje, deklarowany model, JumpReLU, szerokość 16 384 i L0 = 60. Sumy SHA-256 konfiguracji i LFS wag zapisano w [metadanych wybranych transkoderów](atlas_12b_27b_metadata.json).

## Protokół

Przyjąć definicje interwencji i odczytu z [prerejestracji 4B](PREREG_DRAFT.md). Dla capital/pronoun 32/64 bloków FIT/TEST po 4 rekordy, dla SVA/IOI 16/32 po 8. Ustalić identyczne identyfikatory leksykalne i reguły wyboru między rozmiarami, raportować osobno przekrój wspólnych komórek i komórki specyficzne dla modelu. Nie dobierać komórek 12B na podstawie wcześniejszych efektów 4B. Przed FIT przygotować szablony, sprawdzić jednokrokowość obu odpowiedzi, udokumentować świeżość bloków względem wyników B. Rezerwy wyłącznie na FIT, po bramkach zgodności i sygnału. Test otworzyć dla zamrożonej listy maksymalnie czterech komórek.

Podmiana na wyjściu pre-FFN RMSNorm w ostatnim tokenie. Lokalny cel to delta `post_ffn_norm(mlp(z))`, a jawne wstrzyknięcie tej delty testować przed resztą na pełnym tekście. Dawki 0,05/0,10/0,25/0,5/1/2. Zero, Taylor, TC, ridge FIT, IG4/IG8 i HVP2 jak dla 4B. Główne kontrasty: Taylor–TC przy 0,05, TC–Taylor przy 1, IG4–TC przy 1. Względny RMS odczytu i sparowany bootstrap blokowy. Pokazać k/n komórek, nie traktować wspólnych modeli, leksemów ani warstw jako niezależnych replik populacji. Przy 0–1 mierzalnej komórce raport wykonalności lub opis komórki.

Bramki jak w 4B: przypięte wagi i tokenizer, rzeczywiste ścieżki hooków, sham, niezerowa czułość, równoważność pełnego forwardu i wstrzyknięcia natywnej delty, obie konwencje TC i FVU, dokładność pary logitów ≥0,80 i mediana bezwzględnej zmiany przy c=1 ≥0,5. Na BF16 zapisać rzeczywistą deltę po zaokrągleniu, sprawdzić wierność małej dawki. Użyć pełnej gałęzi tekstowej. Nie skracać sufiksu przed odrębną walidacją absolutnych pozycji i maski attention.

## Wykonanie i zasoby

- Model ok. **24,375 GB** na dysku, trzy plain TC po **0,503 GB**, razem ok. **25,89 GB** przed bibliotekami i wynikami. Zaplanować przynajmniej **40 GB wolnego** na dane w jednej kopii. Potwierdzić dostęp do przypiętej bazy HF na hoście wykonawczym.
- Host kosztorysu **RTX A6000 48 GB VRAM, ok. 50 GB RAM**. Załadować BF16 i jeden TC naraz. JVP/HVP liczyć tylko na lokalnej funkcji, z FP32 jak w 4B. Zbierać wyłącznie potrzebne pozycje/logity. W pilocie zapisać osobno szczyt RAM/VRAM modelu i lokalnych predyktorów, także przy wczesnej warstwie i najdłuższym wejściu.
- Scenariusz wykonawczy **1–4 h, 0,69–2,76 USD** czasu poda według stawki 0,69 USD/h. To plan, czas ma potwierdzić pilot. Limit projektu 3 h pracy pomiarowej, przerwać przed pełnym etapem przy ETA >4,5 h. Pobieranie i przygotowanie poda uwzględnić osobno w kosztorysie. [Cennik Pods](https://www.runpod.io/pricing)
- Pilot mierzy ładowanie, najdroższy zestaw przy rzeczywistym batchu, FIT ridge i wszystkie klasy odczytów. Runner ma atomowy zapis per blok/komórkę/dawkę, licznik postępu i ETA, restart po próbie częściowego zapisu. Po zatwierdzeniu runnera i warunków BF16 zamrozić commit i tag, przejść niezależną bramkę oraz `research_checks launch`.

**Przed kolejką:** runner i syntetyczny test wznowienia, sprawdzenie konfiguracji i ścieżek tekstowych 12B na hoście, niezależna recenzja wykonawcza, dostęp i zgoda na płatny start. Reguły selekcji i raportowania 12B oraz 27B zamrozić przed poznaniem wspólnego TEST 4B. Porównania opisywać według rzeczywistej warstwy i zaznaczyć, czy użyto rezerwy. Przy granicznej ETA 4,5 h koszt samego poda wynosi ok. 3,11 USD. Wagi i instancja pozostają nieuruchomione. [Niezależna recenzja projektu](RECENZJA_ASTRA_12B_27B.md)

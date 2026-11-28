# B na Gemmie 3 27B — plan pilota, 27.11.2026

Status: projekt do niezależnej recenzji. Checkpoint `google/gemma-3-27b-pt` i jednowarstwowy plain JumpReLU Gemma Scope 2 16 384, `l0_medium`. Rewizje, rozmiary i sumy LFS w [metadanych](hf_metadata.json). Użyć `transcoder/layer_<L>_width_16k_l0_medium`. Warstwy dopasowane według znormalizowanej głębokości do 4B i 12B, przed wynikami. Wynik dotyczy tego checkpointu i transkoderów.

| Odczyt | Warstwa główna | Jedyna rezerwa |
|---|---:|---:|
| capital | 40 | 31 |
| pronoun | 53 | 40 |
| SVA | 31 | 40 |
| IOI | 53 | 31 |

Sprawdzono wszystkie trzy przypięte konfiguracje, deklarowany model, JumpReLU, szerokość 16 384 i L0 = 60. Sumy SHA-256 konfiguracji i LFS wag zapisano w [metadanych wybranych transkoderów](atlas_12b_27b_metadata.json).

## Protokół

Zachować protokół porównawczy opisany dla [4B](PREREG_DRAFT.md) i [12B](PLAN_12B.md). Każde zadanie ma 128/256 rekordów FIT/TEST ze wspólną regułą tworzenia bloków. Warstwy zapasowe tylko gdy główna komórka odpada na bramce FIT. Na TEST lista jest zamrożona. Z góry wykazać świeżość bloków, porównywalność szablonów, pozycję i tokenizację. Gdy 27B odrzuci format, dowód zakresu stanowi niepowodzenie bramki, bez zastępowania przypadków po TEST.

Interwencja na pre-FFN RMSNorm i wstrzyknięcie delty po post-FFN RMSNorm przed resztą. Jeden pełny tekstowy forward na wariant, z wejściami zgodnymi z BF16 po sprawdzeniu zaokrąglenia dawki 0,05. Dawki 0,05/0,10/0,25/0,5/1/2. Porównać zero, Taylor, TC, ridge FIT, IG4/IG8 i HVP2. Główne kontrasty przy dawkach 0,05 i 1 jak w 4B. Raportować wyniki i sparowane CI per komórka, k/n oraz różnice jakości i kosztów na przekroju wspólnych komórek. Współdzielenie danych między rozmiarami oznacza zależność obserwacji.

Bramki techniczne i sygnałowe jak w 4B. Przy pełnym tekście potwierdzić zgodność absolutnych pozycji i maski w głębszych warstwach. Zmierzyć koszt odczytu dla najdłuższej sekwencji oraz szczyt buforów podczas lokalnego JVP/HVP. Sprawdzić sham, wierność hooka w warstwach lokalnych i globalnych, obie konwencje TC, odczyt wstrzykniętej natywnej delty i skutki zaokrąglenia.

## Wykonanie i zasoby

- Model ok. **54,865 GB** na dysku, trzy plain TC po **0,705 GB**, razem ok. **56,98 GB**. Przewidzieć **80 GB wolnego** na pojedynczy staging z buforem. Przy kopiowaniu równoległym cache i materiałów wymagania rosną. Potwierdzić dostęp do HF na docelowym hoście.
- Host kosztorysu **A100 PCIe 80 GB VRAM, ok. 117 GB RAM**. Sama baza ma ok. 55 GB wag. Trzymać jeden TC naraz, w FP32 tylko lokalny moduł badanej warstwy i konieczne bufory. Ustawić batch na podstawie pomiaru, odczytywać wyłącznie końcowe pozycje. Warunkiem skalowania jest pomiar rezerwy VRAM po ładowaniu i przy wszystkich przebiegach pochodnych, nie tylko przy czystym forwardzie.
- Scenariusz **2–6 h, 4,18–12,54 USD** czasu poda na stawce 2,09 USD/h. Finansowo liczy się też przygotowanie uruchomionego poda. Limit projektu 4 h pomiaru, bramka wstrzymania pełnego etapu przy ETA >6 h. [Cennik Pods](https://www.runpod.io/pricing)
- Uruchomić techniczny pilot na docelowym hoście i niebadanych materiałach. Zmierzyć ładowanie, najszerszy koszt odczytów natywnych, JVP/HVP, FIT ridge oraz RAM i VRAM. Syntetyczne wznowienie i atomowy zapis na każdym bloku, zamrożenie commit+tag i niezależny pre-run przed kanonicznym startem. Koszt raportować osobno za setup, pomiary i prognozy.

**Przed kolejką:** ten sam runner i bramki zweryfikowane dla 27B, zgoda na host, niezależna recenzja wykonawcza. Reguły selekcji i raportowania zamrozić przed poznaniem wspólnego TEST 4B, a porównania oznaczać rzeczywistą warstwą i flagą rezerwy. 27B pozostaje trzecim krokiem po 4B i 12B. Metadane są przygotowane, wagi i pod pozostają nieuruchomione. [Niezależna recenzja projektu](RECENZJA_ASTRA_12B_27B.md)

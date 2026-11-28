# B na Gemmie 3 4B — projekt pilota, 27.11.2026

**Stan: projekt do niezależnej recenzji.** Rekomendowany model to `google/gemma-3-4b-pt` z publicznym, jednowarstwowym TC Gemma Scope 2. To pierwszy krok poza dotychczasowy zakres B, przy zachowaniu rodziny Gemma 3 i wariantu bazowego. Dwa większe checkpointy zwiększają koszt i nadal mają tylko jednowarstwowe TC. Porównanie dotyczy tego checkpointu i ustalonego atlasu. Różnica wobec 1B nie identyfikuje wpływu samej liczby parametrów.

## Zasoby i wykonalność

Sprawdzenie lokalne wykazało ok. 3,82 GB wolne na C:, 15,9 GiB RAM ogółem i ok. 4,2 GiB wolnego RAM w chwili odczytu oraz Intel UHD Graphics 620. Jednorazowe składowanie checkpointu 4B i trzech plain TC wymaga co najmniej 9,61 GB przed tokenizerem, cache i wynikami. Wersja z jedną warstwą również przekracza wolny dysk. Pełne wagi BF16 zajmują ok. 8 GiB, a FP32 ok. 16 GiB, w obu przypadkach przed aktywacjami. Dla CPU potrzebny jest host z co najmniej 24 GiB RAM i wydajnym BF16 lub dotychczasowy strumieniowany FP32 na hoście z szybkim dyskiem. W obu wariantach przewidzieć min. 20 GB wolnego przy pojedynczej kopii wag. Pomiary pamięci i czasu na tym hoście są wymagane przed długim biegiem.

| Wariant | Host do kosztorysu | Planistyczny czas 2–4 komórek | Koszt instancji |
|---|---|---:|---:|
| 4B, lokalny CPU po zapewnieniu zasobów | ≥24 GiB RAM, 20 GB wolnego, jedna kopia | rząd 2–12 h, niezmierzone | lokalny |
| 4B, po osobnej zgodzie C | RTX 4090 24 GB, 41 GB RAM, ≥20 GB wolnego | budżet planistyczny 0,5–3 h | 0,45–2,67 USD |
| 12B, koszt alternatywny | RTX A6000 48 GB, 50 GB RAM, ≥40 GB wolnego | scenariusz 1–4 h | 0,69–2,76 USD |
| 27B, koszt alternatywny | A100 PCIe 80 GB, 117 GB RAM, ≥80 GB wolnego | scenariusz 2–6 h | 4,18–12,54 USD |

Ceny godzinowe publicznego cennika to odpowiednio 0,89, 0,69 i 2,09 USD, przed dyskiem i podatkami. Przedziały to scenariusze budżetowe, bez pomiaru przepustowości na docelowym urządzeniu. Na CPU historyczny punkt odniesienia to 3,01 h pierwotnej kampanii EXT-B Gemma 2 2B, o innym zakresie. Nie służy do bezpośredniej ekstrapolacji. RTX 4090 pozostawia ok. 16 GB nominalnego miejsca po samym checkpointcie 4B. Użycie aktywacji i buforów zmierzy pilot, z krótkimi sekwencjami i bez przechowywania tensora pełnych logitów dla wszystkich pozycji. [Cennik RunPod](https://www.runpod.io/pricing) · [Lokalny historyczny punkt odniesienia](../ext_B_20261119/pilot_gemma-2-2b.json)

## Implementacja i odbiór

1. Osobny runner i osobne katalogi jednostek w ramach projektu. Z B-WIDE2 przenieść reguły `task_records`, `collectR`, `equivR` oraz konwencję FVU z EXT-B. Z B-NATCMP17 przenieść specyfikację porównań, a z `cmp.py` formuły IG/HVP, ridge i schemat jednostki. Zamrożone importy i ich zależności związać z tożsamością kodu. Nie uruchamiać `natcmp17.py` po podmianie pojedynczej stałej. Jego lista 17 komórek i loader są historyczne.
2. Gemma 3 4B jest checkpointem multimodalnym. Uruchamiać wyłącznie gałąź tekstową i właściwą głowę logitów. Po sprawdzeniu indeksu wag związać klucze gałęzi tekstowej, ewentualny prefiks `language_model`, rzeczywisty BOS, ustawienia attention i sposób normalizacji. Dotychczasowy `Stream` i `run_from_patch` były testowane inaczej. Nie zakładać równoważności skracanego sufiksu w tej wersji Transformers, ponieważ warstwy przesuwne/globalne i pozycje muszą zachować absolutną numerację. Ścieżką bazową jest pełny tekstowy forward, a sufiks wolno dodać po równoważności i recenzji.
3. Osobno zamrozić aneks numeryczny dla BF16 i GPU. Wariant projektowy ładuje bazę w BF16, wykonuje lokalne `post_norm(MLP)` z odłączoną kopią wag FP32 i liczy TC, ridge oraz metryki w FP32. Zapisuje faktycznie podmienione wartości po zaokrągleniu na hooku, raportuje zachowanie `c=0.05` i używa tej samej reprezentacji w porównaniach. BF16 pracuje na natywnym odczycie pełnej bazy. Test równoważności w pilocie jest konieczny, bo takie rozdzielenie precyzji może zmienić odczyt i ranking.
4. Kolejność po zapewnieniu hosta i dostępu do HF: implementacja runnera i danych, syntetyczny end-to-end z awarią i wznowieniem, zamrożenie przez commit i tag, niezależny pre-run, `research_checks launch` dla uprawnionego pilota. Pilot uruchamia tę samą konfigurację sprzętu, wątków, batcha i backendu co dalszy bieg. Zmierzyć osobno najdroższą długość sekwencji/wczesną warstwę, FIT ridge, ponowne odczyty, kwadraturę i peak RAM/VRAM. Budżet projektu to 2 h na GPU lub 8 h CPU. `tools/pilot_gate.py` ma zatrzymać etap, jeśli ETA przekroczy 1,5× limit (3 h GPU albo 12 h CPU). Raportować każdą składową kosztu, a nie koszt odczytu uśredniony z ukrytym kosztem FIT.
5. Zapis atomowy po jednostce FIT (komórka × szablon × dawka) i pomiarowej (komórka × dawka × blok), z % i ETA. Tożsamość klucza obejmuje dane, kod, id i hash wag, konwencję wejścia, dtype, odczyt i dawkę. Wznowienie pomija wyłącznie kompletne zgodne rekordy. Osobny wynik `PILOT_OVER` przy długu czasowym.

## Materiał do B i kolejki

Osobne plany kolejnych rozmiarów zawierają dobór warstw, bramki i kosztorysy. [Gemma 12B](PLAN_12B.md) · [Gemma 27B](PLAN_27B.md)

W B jedna tabela uzupełniająca obejmie checkpoint, zadania, warstwy, wynik bramek, H1–H3 jako k/n oraz koszty. Gdy przejdzie jedna komórka, pokazać tylko jej opis. Gdy nie przejdzie żadna, pokazać pełny lejek kandydatów, techniczny status kontroli i brak zakresu do oceny hipotez. Jeśli przejdą co najmniej dwie, efekt należy opisać w granicach tych zadań i warstw. Przy wyniku zależnym od BF16 aneks ogranicza porównywalność z historycznym FP32.

**Przekazanie do recenzji.** Sprawdzić zgodność hooków z configiem i implementacją gałęzi tekstowej, sens kryteriów numerycznych, wdrażalność blokowania i koszt. Metadane i projekt gotowe do przeglądu. Kolejka wykonawcza pozostaje zablokowana do dostępnego hosta, potwierdzenia dostępu HF, implementacji runnera, manifestu i adekwatnej recenzji. Brak pomiarów modelowych, pobrań wag i uruchomionej instancji.

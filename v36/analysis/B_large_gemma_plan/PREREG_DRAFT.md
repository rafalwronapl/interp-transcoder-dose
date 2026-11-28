# B-GEMMA4B — szkic prerejestracji, 27.11.2026

Status: projekt przed zamrożeniem. Pierwszy etap to wybór komórek wyłącznie na FIT, później osobne zamrożenie manifestu TEST. Jednostka naukowa to komórka zadanie × warstwa, w jednej Gemmie 3 4B PT. Uogólnienie dotyczy nowych kontekstów w obrębie zadania. Modelem zastępczym jest zawsze plain JumpReLU Scope 2 16 384 z katalogu `transcoder/layer_<L>_width_16k_l0_medium` (katalogowe L0 = 60).

## Komórki i dane

| Rodzina odczytu | Pierwsza warstwa | Jedyna rezerwa |
|---|---:|---:|
| capital | 22 | 17 |
| pronoun | 29 | 22 |
| SVA | 17 | 22 |
| IOI | 29 | 17 |

Warstwy z publicznymi plain TC, numeracja od zera. Pierwszeństwo środkowych/głębokich punktów to decyzja projektowa przed danymi. Gdy FIT głównej komórki odpada na twardej bramce sygnału lub zgodności, stosuje się wyłącznie jej ustaloną rezerwę. Po wyborze najwyżej jedna komórka na zadanie. Po otwarciu TEST lista jest stała. 0–1 przechodzących komórek ogranicza wynik do wykonalności/opisu. Wykazać przepływ wszystkich kandydatów od planu aż po TEST.

Użyć konstrukcji B-WIDE `task_records` i zachować rozłączne jednostki leksykalne FIT/TEST. Zaplanować 32/64 bloki FIT/TEST dla capital i pronoun oraz 16/32 dla SVA i IOI, odpowiednio po 4 i 8 rekordów na blok (128/256 rekordów na zadanie). To zakres porównawczy B-WIDE. Przed zamrożeniem przygotować manifest z deterministycznym nowym seedem `20261127`, identyfikatorami, kierunkami i szablonami. Zestawić go z użytymi listami B i wykazać, które bloki są świeże. Jeżeli pula nie wystarczy według uprzednio ustalonych wymogów, daną rodzinę oznaczyć jako niewykonalną w tym protokole. Nie uzupełniać jej po otwarciu TEST.

Odpowiedzi muszą być jednokrokowe w faktycznym kontekście, sprawdzane przez tokenizację promptu oraz promptu z dopisaną odpowiedzią. Dla każdej pary potwierdzić predykcyjną pozycję ostatniego tokenu promptu, poprawną maskę i BOS. Logity pary odpowiedzi różnicować w kolejności z manifestu. Przy odbiorze raportować strata szablon × kierunek oraz powtórzenia leksemów w blokach i między zadaniami. Świeżość oznacza prospektywny holdout tego protokołu. Sama zmiana seedu nie wystarcza do stwierdzenia świeżości.

## Interwencja, metody i bramki

`z` jest wyjściem pre-FFN RMSNorm w ostatniej pozycji tokenu promptu. `d = z_dawcy − z` i `z_c = z + c·d`; pozycja dawcy wynika z oddzielnego forwardu. Cel lokalny to `f(z_c) − f(z)`, gdzie `f = post_ffn_norm ∘ mlp`. Predykcje wstrzykują tę deltę na wyjście post-FFN RMSNorm, przed dodaniem resztowym, w pełnej natywnej Gemmie. Skip residualny jest poza interwencją. Dawki `0.05, 0.1, 0.25, 0.5, 1.0, 2.0`.

- Zero. Taylor to JVP przy `z` po wektorze `c·d`. IG4/IG8 to średnia JVP w 4/8 środkach równych części odcinka. HVP2 to Taylor z połową drugiej pochodnej kierunkowej w `z`. TC to różnica dwóch ocen tego samego transkodera. Ridge dopasować jak w B-WIDE na natywnych deltach FIT, oddzielnie dla dawki i szablonu, z wyborem hiperparametrów tylko na FIT. Koszt uczenia raportować obok kosztu wnioskowania.
- **Twarda bramka techniczna.** Tożsamość rewizji i wag, zgodność hooków, odczytu i tokenizacji, same-value sham oraz mierzalna kontrola wstrzyknięcia. Przed zamrożeniem doprecyzować tolerancje na niebadanych technicznych przykładach. Sprawdzić FP32 w obrębie funkcji lokalnej, porównać podmianę `z_c` z wstrzyknięciem dokładnej delty, sprawdzić `c=0.05` po BF16 i skutki zaokrąglenia. Wymagane bezpośrednie sprawdzenie \(x,y\) na zwykłym tekście, poza zadaniami. Zachować kontrolę B: obie konwencje wejścia (pełne `z`, `z` bez gain), ustalone minimum centrowanego FVU z progiem `≤0.50`, preferencja zgodna z configiem przy remisie. Raportować oba wyniki, rankingu metod na FIT nie używać do doboru konwencji.
- **Twarda bramka sygnału.** Tak jak w B-WIDE, dokładność bazowej natywnej pary logitów `≥0.80` i mediana `|zmiany marginesu po interwencji|` przy `c=1 ≥0.5` logita. Kandydatów ocenia się na FIT. Po zamrożeniu tę samą regułę stosuje się jako kwalifikację analizy TEST. Ujemny wynik bramki na TEST oznacza komórkę niemierzalną dla tego kryterium, bez zastąpienia jej rezerwą.
- **Twarda bramka wykonawcza.** Pilot czasu i ETA według [planu](PLAN.md). **Doradcze.** Rozkład sign-regime, zgodność logitów po obu kierunkach, metryka wektora, FVU na zadaniach i grupy ryzyka niskiej precyzji. Odczyt przy zerowym mianowniku ma status nieokreślony. Raportować to również dla każdej dawki, bez zamiany kryterium wyboru.

## Hipotezy i raportowanie

- H1: Taylor ma niższy względny RMS odczytu niż TC przy `c=0.05`.
- H2: TC ma niższy względny RMS odczytu niż Taylor przy `c=1`.
- H3: IG4 ma niższy względny RMS odczytu niż TC przy `c=1`.

Jak w B, względny RMS to `sqrt(sum((przewidziana_delta_logit − natywna_delta_logit)^2) / sum(natywna_delta_logit^2))`. Przedział 95% dla sparowanej różnicy RMS metod wyznaczyć z 4 999 prób bootstrapu blokowego, seed `20261127`, z kierunkami i szablonami resamplowanymi łącznie w bloku. Przy powtórzeniach leksemów (zwłaszcza pary krajów i atraktory SVA) zwykły blok może nie uchwycić całej zależności. Pokazać powtórzenia i jawnie ograniczyć interpretację CI. Raportować licznik `k/n` komórek w przewidzianym kierunku, licznik odwrotny, odsetek i opisowy Wilson 95% dla porównywalności z B. Powtórzenia na jednej Gemmie oznaczają wspólną zależność i Wilson nie jest tu przedziałem dla populacji modeli. Bez minimalnego wymaganego odsetka sukcesu. Analizy pozostałych dawek i metod oznaczyć jako wtórne.

Przed TEST zapisać i związać z commitem pełny manifest wybranych komórek, tożsamość importów, wersje środowiska i precyzje, rewizje i hashe wag, raport pilota, zamrożone przewidywania oraz decyzję niezależnego recenzenta. Zmiany specyfikacji po zamrożeniu wymagają jawnego aneksu.

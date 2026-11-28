# B v28 · poprawki po recenzji Sola · 26.11.2026

| Zalecenie | Wprowadzona zmiana i dowód |
|---|---|
| 1. Pochodzenie pierwszych 12 komórek | Abstrakt rozróżnia sześć prerejestrowanych i sześć dodanych post hoc. Zwycięstwa 12/12 i 11/12 pozostają porównaniami błędu punktowego. |
| 2. Status replikacji | Wstęp oraz abstrakt rozdzielają wynik opisowy i niekonkluzywny wynik ścisłego kryterium. §3.1 dodaje formalnie nierozstrzygnięte 6/6 w Gemma przy wymaganym minimum 12. W 14 zmierzonych komórkach poniżej progu sygnału wynik wynosi 14/14 i 9/14. §3.2 podaje 11/12 i 9/12 dla samych komórek pierwotnych. |
| 3–4. IG i dokładne obliczenie | Abstrakt podaje redukcję błędu IG4 o czynnik około 25–73 w pięciu silnych odwróceniach i około 450 w wyjątku. Z plików jednostek ilorazy wynoszą 24,51–73,13 i 448,79. Dokładność bezpośredniego obliczenia wynika z definicji. Doświadczenie określa, jak dobrze wystarczają cztery punkty. |
| 5. Operator i protokół | §2.1 i dodatek A definiują zmienną interwencji, normalizacje, warstwowe artefakty, bramkę znaku marginesu odbiorcy i dopasowanie ridge. Gemma uwzględnia normę po MLP. Llama w replikacji różniczkuje również RMSNorm na wejściu. IG oraz zagnieżdżone JVP dla HVP2 używają operatorów pierwszej macierzy i ścieżki w znormalizowanych współrzędnych. Bypass odbiorcy jest zachowany. Źródła: ext_B_20261119/run.py i extlib.py, B_wide_20261121/run.py i tier3.py, B_wide2_20261125/bwide2.py, B_native_cmp_20261125/cmp.py. |
| 6. Kontrola Llamy | §3.1 podaje wzrost błędu w 3/4 komórek i utrzymanie ścisłego odwrócenia we wszystkich czterech. Zmienia się również natywny cel, więc rerun nie izoluje obciążenia wcześniejszego adaptera. |
| 7. Koszt i HVP2 | §3.3 podaje czas IG4 względem TC w obu kierunkach (3 i 3), najszybszą dokładną ewaluację w sześciu komórkach i odmienną funkcję aproksymowaną w second-order attribution patching. W dodatku pełne mediany sześciu metod wyliczone z 36 plików jednostek. W kodzie trzy powtórzenia bez odrębnej rozgrzewki, gęsta projekcja, bufor IG i dwa końce TC. Pilot zapisał cztery wątki; wersji biblioteki i modelu CPU nie przypisano wstecz. |
| 8. Próba dodatkowa | §4 i dodatki D–E ujawniają zmienioną bramkę FVU. Plik result_gemma-2-2b.json zawiera sześć dawek i analizę, log pokazuje 20/20 ukończone 22 listopada. Wcześniejszy STOP dotyczył pierwotnej bramki; ramię ukończono po aneksach. Próba 270M ma własny zakres. 52/54 scenariuszy kwalifikacji i konsekwencje dla głównej próby pozostają w dodatku. |
| 9. Nulle | §4.2 wyjaśnia, że 0,74 i 0,75 dotyczą tej samej próby, lecz innych losowań. TC MSE / mediana z 32 permutacji daje 0,739967 w ext_B_20261119/result_gemma-3-270m.json, a z 512 daje 0,751696 w b_null_k512_20261120/result.json. Wersja 32 ma iso 0,102777 i cov 0,074534. Mechanizm kierunkowy opisany jako interpretacja. Ablacja zachowuje kod bazowy. AB_five_experiments_20261103/B_mechanism dotyczy wcześniejszych kontroli mechanizmu. |
| 10. Der i pilot | §1.1 określa zgodność znaków jako porównywalną przy różnych interwencjach, celach i miarach. §4.4 podaje niekonkluzywne rozstrzygnięcie ramienia cech i nieudaną kontrolę liniowości 0,103 wobec 0,05. |

## B2, czyli kierunkowe odwrócenie rankingu

Wszystkie trzy przypadki już występowały razem w §4.3. Skip można znaleźć w angielskim zapisie „6,864 vs 10,722”. Doprecyzowano trzeci przypadek i dodano lokalne wyjaśnienie przez projekcję błędu na gradient odczytu. W pierwszych dwóch zestawieniach badana jest ta sama warstwa Gemmy.

- Ridge i TC przy pełnej dawce: pierwiastki mean_vector_squared_error to 740,4501 i 873,3561, a względne błędy odczytu 0,280527 i 0,101149. Źródło: AB_confirmatory_execution_20261101/B_descriptive_analysis_v9/result.json, full, equal_main_energy_mixture.
- Skip i TC: przy 0,05 wektorowe MSE 6863,993 i 10722,013. Skip ma mniejszy błąd wektorowy przy każdej dawce, lecz większy błąd odczytu od 0,05 do 1. Źródło: ext_B_affine_20261120/result.json.
- Trening jakobianowy: Qwen3-0.6B, pojedyncza lambda, eksploracyjna interpretacja zachowanych wyników z pracy towarzyszącej. Recenzja obejmowała interpretację, bez pełnego audytu surowych danych tego ramienia.

## Literatura i dodatkowe kontrole

Włączono AtP* (źródła fałszywych negatywów), pracę o metrykach patchingu i przewodnik po jego interpretacji. [Kramár i in.](https://arxiv.org/abs/2403.00745) · [Zhang i Nanda](https://arxiv.org/abs/2309.16042) · [Heimersheim i Nanda](https://arxiv.org/abs/2404.15255)

Preprint Bazána Sáncheza jest wystarczająco bliski, by go cytować. Autor opisuje prospektywny test na trzecim systemie i interwencje w połowie amplitudy. Mierzy preaktywację cechy w modelu zastępczym. W bibliografii jawnie oznaczono publikację jako preprint autora. Nie przeprowadzono reprodukcji jego danych. Opcjonalne szerokie odniesienia SAEBench i Geiger pominięto, ponieważ cztery dodane teksty dotyczą bezpośrednio metody porównania. [Pełny tekst autora](https://www.researchgate.net/publication/411174256_One_Midpoint_Intervention_Predicts_Full_Sparse-Feature_Ablation_Effects_Across_Three_Transcoder_Replacement_Systems)

Dodatek z siatką podaje 306 względnych błędów odczytu (17 komórek × 6 dawek × 3 metody), sprawdzonych z wektorów y w B_wide2_20261125/units, oraz 51 gotowych przedziałów sparowanych z result_cells.json. Opisano wszystkie dziewięć pozycji odrzuconych. Wpisy przedziałów pochodzą z zamrożonej analizy; bootstrapa w tej redakcji nie powtarzano. Przy tabelach kosztu dodatkowo 36 wartości z unit.sec. Dotychczasowy verify_v28_numbers.py nie obejmuje tych dwóch nowych plików tabel, które zbudowano bezpośrednio z wyników i sprawdzono przy generowaniu.

W kontroli pokrywania się imion usunięto bloki pierwszej macierzy z dowolnym z pięciu wspólnych imion. Zostało 236 rekordów. Przy dawce 0,05 TC/Taylor/ridge mają błędy 1,2529/0,1177/1,5315, przy pełnej 0,1028/1,2735/0,2660. Kolejność jest zachowana. W podpisach rysunków 2 i 3 wskazano procenty. Dawka jest określana względem różnicy donor–recipient. Nowego eksperymentu dla secant i nowych pomiarów norm edycji nie wykonywano. Rozszerzenie IG do 17 komórek czeka na odrębny wynik zgodnie z pakietem.

## Walidacja

Niezmieniony verify_v28_numbers.py zwrócił A ok i B ok. Abstrakt ma 1788 znaków źródła ze spacjami i podziałem akapitów (limit 1920). build.py złożył 29 stron bez ostrzeżeń i widocznych „??”. Zachowano obie wymagane zaślepki. Redakcja nie zmienia żadnego pierwotnego wyniku eksperymentu.

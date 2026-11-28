# Recenzja wyników B-WIDE2 i B-NATCMP (Claude Opus 5.5, 26.11.2026)

Liczby przeliczyłem od zera z surowych jednostek (`units/`, `units_close/`) własnym skryptem
`docs/audyty_2026-11-26/recenzja_bwide2_bnatcmp.py`. Skrypt nie importuje kodu laboratorium: rel_rms, Wilson,
bootstrap blokowy B=2000 i ziarno są moje. Wynik jest w `recenzja_bwide2_bnatcmp_out.json`. Nie uruchamiałem modeli.

## 1. B-WIDE2

### Zgodność z PREREG
- Kolejność zdarzeń: zamrożenie (tag `freeze/B_wide2/20261125`) 25.11 10:35, potem `SELEKCJA.json`/`PLAN.json` 13:29,
  potem pierwsza jednostka TEST 13:38 (domykające od 14:08, `units/fit/` od 14:42). Selekcja (mediana |Δy| i trafność
  natywna na FIT) poprzedza TEST i nie używa predyktorów. Sam plik SELEKCJA.json zawiera tylko `med`/`acc`. **OK.**
- `PROGNOZY.json` ma mtime 10:34 i jest w zamrożonym commicie, więc powstał przed selekcją. **OK.**
- Uwaga: `SELEKCJA.json`, `PLAN.json`, `result*.json` i `units/` są nadal **niezacommitowane** (`git status ??`).
  Trzeba je zacommitować przed cytowaniem w artykule; mtime nie jest dowodem.
- Bez zastrzeżeń merytorycznych. Zaplanowano N=26: 18 komórek z planu doboru plus 8 nietestowalnych par bez reagującej warstwy (L-1).
  Jedna komórka (Qwen L24 sva) odpadła na G3 na TEST (mediana 0,45).

### Przeliczenie (mianownik n=17 testowalnych z N=26; Wilson 95%)
| miara | k/n | % | CI Wilsona | bez Llamy (n=10) | tylko Llama (n=7) |
|---|---|---|---|---|---|
| Taylor<TC przy c=0,05 (punktowo) | 17/17 | 100 | 81,6–100 | 10/10 | 7/7 |
| TC<Taylor przy c=1 (punktowo) | 14/17 | 82,4 | 59,0–93,8 | 10/10 | 4/7 |
| R (CI blokowe, 3 kontrasty) | 12/17 | 70,6 | 46,9–86,7 | 9/10 (90%, 59,6–98,2) | 3/7 |
| U (reguła z FIT bije stałe) | 16/17 | 94,1 | 73,0–99,0 | 9/10 | 7/7 |
| UT (reguła przeniesiona vs najlepsza stała post hoc) | 12/17 | 70,6 | 46,9–86,7 | 8/10 | 4/7 |
| P (TC najlepszy przy c=1, CI) | 7/17 | 41,2 | 21,6–64,0 | 5/10 | 2/7 |
| ridge<TC przy c=1 (punktowo) | 9/17 | 52,9 | 31,0–73,8 | 5/10 | 4/7 |
| ridge istotnie lepszy od TC (CI lo>0) | 6/17 | 35,3 | 17,3–58,7 | 3/10 | 3/7 |
Wszystkie flagi komórek zgadzają się z `result.json` (0 rozbieżności). U przeliczyłem punktowo (16/17) i wynik zgadza się z klasą U w raporcie.
Domknięcie Llamy (operator Site3R, stare warstwy): R 4/4, TC<Taylor przy c=1 4/4. **Liczby raportu są poprawne.**
Przypis (werdykty formalne PREREG): H-U WSPARTE (małe n); H-R, H-UT i H-P NIEROZSTRZYGNIĘTE (dolne granice Wilsona 46,9/46,9/21,6 < 50);
Llama: zastrzeżenie usunięte (4/4, lo=51,0).

### Trafność prognoz
Wartości mieszczą się w 80-procentowych przedziałach dla n_testowalne (17 w [11,19]), R, U, UT, P, small, full i ridge.
Poza przedziałem jest N=26 (prognoza [20,24]). Punktowo R wyszło niżej niż prognoza (71 wobec 85), ridge wyżej (53 wobec 35).
Werdykty: trafione H-U i H-P, chybione H-R (prognoza WSPARTE, p=0,75) i H-UT (prognoza WSPARTE, p=0,5). Domknięcie 4/4 trafione (p=0,75).
Chybiona jest prognoza „błąd TC przy c=0,05 niższy po naprawie w ≥3/4”: błąd wzrósł w 3/4 komórkach (np. L10 0,68→0,79).
„Najsłabsze ogniwo” wskazane w prognozie (Gemma-3/Qwen ioi i sva) okazało się nietestowalne, a faktycznym słabym ogniwem była **Llama na nowych warstwach**.

### Dlaczego R spada z Llamą (90% bez niej, 71% z nią)
Nie z powodu naprawy operatora: na starych warstwach z tym samym Site3R jest 4/4. Na świeżych warstwach Llamy
(L11 pronoun, L11 sva, L15 pronoun) TC **nie** wygrywa z Taylorem przy c=1, a najlepszą stałą metodą jest tam ridge.
L15 ioi przegrywa tylko na CI. To efekt warstwy/odczytu w jednym modelu: 3 z 5 porażek R pochodzą z jednego modelu.
Teza „TC wygrywa przy pełnej dawce” jest więc zależna od warstwy także w Llamie. Na poziomie modeli 4/5 ma TC<Taylor
przy c=1 we wszystkich testowalnych komórkach, Llama ma 4/7. Strona małej dawki (Taylor<TC) jest bez wyjątku: 17/17, 5/5 modeli.

### Czy „ridge bije TC w 53%” osłabia tezę
Osłabia tylko tezę, że TC jest najlepszym predyktorem przy pełnej dawce, i tę tezę należy porzucić:
P = 7/17, a istotnie ridge>TC w 6/17. Tezy o **zmianie rankingu Taylor↔TC** nie osłabia, bo ridge do niej nie wchodzi.
Ridge to mapa nadzorowana, która wymaga 128 natywnych Δ na FIT na każdą dawkę i szablon, a więc dostępu do f.
Liczba 53% jest punktowa; istotnych przewag jest 35%. W artykule należy podawać obie.

### Niezależność
Rekordy FIT/TEST są te same co w B-WIDE (ten sam SEED), komórki dzielą 5 modeli, 5 komórek „extra” dzieli model i odczyt z primary,
a TEST innych warstw był oglądany. Właściwe nazwanie: replikacja na sąsiednich warstwach tych samych rekordów, a nie niezależna próba.
Efektywne n leży bliżej 5 (modele) niż 17. Wilson jest optymistyczny; klastrowe CI jest w raporcie (R 50–100, UT 57–92).
Komórek B-WIDE i B-WIDE2 nie wolno sumować do „29 komórek” jako niezależnych.

### Co wolno napisać
„Na 17 świeżych komórkach (warstwy z silnym sygnałem, wybrane na FIT) Taylor bije TC przy c=0,05 w 17/17 (100%, CI 82–100%).
TC bije Taylora przy c=1 w 14/17 (82%, 59–94%), z czego w 10/10 poza Llamą; w Llamie tylko w 4/7.
Reguła dawki zamrożona z B-WIDE bije najlepszą stałą metodę wybraną post hoc w 12/17 (71%, 47–87%).”
Nie wolno pisać, że reguła przeniesiona „generalizuje” bez dopisku „NIEROZSTRZYGNIĘTE”, ani że TC jest najlepszy przy c=1.

## 2. B-NATCMP

### Przeliczenie (c=1, rel_rms; kontrast metoda−TC, bootstrap blokowy)
| komórka | TC | IG4 | IG8 | HVP2 | Taylor | ridge |
|---|---|---|---|---|---|---|
| gemma-3-270m L15 pronoun | 0,101 | 0,0036 | 0,0009 | 0,659 | 1,281 | 0,265 |
| gemma-3-1b L22 capital | 0,572 | 0,0122 | 0,0030 | 1,355 | 0,942 | 0,836 |
| gemma-2-2b L22 sva | 0,187 | 0,0076 | 0,0019 | 0,453 | 0,452 | 0,235 |
| Qwen L22 capital | 0,283 | 0,0039 | 0,0009 | 0,441 | 0,522 | 0,647 |
| Qwen L22 ioi | 0,987 | 0,0022 | 0,0005 | 0,220 | 0,308 | 0,656 |
| Llama L14 ioi | 0,139 | 0,0024 | 0,0006 | 0,396 | 1,106 | 0,915 |
- H1 IG4<TC: 6/6 (100%, Wilson 61–100), wszystkie CI hi<0. H2 IG8<TC: 6/6. H3 HVP2<TC: 1/6 (17%, 3–56); w 5/6 HVP2 jest istotnie **gorszy** od TC.
  Wyjątkiem jest Qwen ioi, gdzie TC jest bezużyteczny. Bez Qwen ioi: 0/5.
  Przypis PREREG: H1 i H2 WSPARTE (małe n), H3 NIEROZSTRZYGNIĘTE (główny), OBALONE w czułości bez Qwen ioi.
- Prognozy: H1/H2 trafione (6/6 przewidziane); dla HVP2 p=0,55 było zbyt optymistyczne. HVP2 przy dużym v rozjeżdża się (przy c=2 w gemma-2 rel 3,1).
- Skala: IG4 ma błąd o 1–2,5 rzędu wielkości mniejszy niż TC, czyli jest praktycznie dokładny. To było przewidziane w PREREG §1:
  IG→Δf przy k→∞, a funkcja jest gładka.

### Koszt (czas ściany, mediana po dawkach, partia 256, CPU)
- Natywny Δf (1 przejście f) zajmuje 0,03–0,29 s i jest **najtańszy ze wszystkich**, także od TC (0,20–4,7 s).
- TC jest najwolniejszy w 3/6 komórek (Qwen, Llama: 2,9–4,7 s; TC circuit-tracer jest większy od MLP).
- IG4 kosztuje 0,25–4,0 s (≈ 4 JVP), czyli tyle co TC lub mniej poza Gemmą.
- Według globalnej mediany z `result.json`: natywny 0,08 s, Taylor 0,24, HVP2 0,72, IG4 1,02, TC 1,82, IG8 2,01.
- Wniosek: przy dostępie do f TC nie wygrywa ani dokładnością, ani kosztem. Jego jedyną przewagą jest to, że nie potrzebuje f/jakobianu i daje rozkład na cechy.
  Zastrzeżenia: jeden CPU, 1 powtórzenie dla IG/HVP, czas zależy od implementacji; koszt teoretyczny w JVP jest w `result.json`.

### Ocena
IG dorównuje TC i go przewyższa za koszt rzędu kilku JVP, porównywalny z TC. HVP2 nie dorównuje.
Porównanie z natywnym Δf pokazuje jednak, że cała dyskusja „który predyktor Δ przy c=1” ma sens wyłącznie w reżimie **bez dostępu do f**.
Tam TC jest jedyną badaną opcją. Wybór 6 komórek znał wyniki Taylor/TC, ale dla IG/HVP było to bez znaczenia (nowe metody).

## 3. Co to zmienia w artykule B (`papers/B_v22_20261125/main_v26.tex`) — propozycje, bez edycji
**Abstrakt (dopisać po zdaniu o B-WIDE):**
"A preregistered replication on 17 fresh layer-cells of the same records (layers chosen on FIT by native signal only) repeats the low-dose side without exception (Taylor < TC at $c=.05$ in 17/17, 100\%, CI 82--100\%) and the high-dose side outside Llama (TC < Taylor at $c=1$ in 10/10; 14/17 overall, 82\%, CI 59--94\%); in Llama TC wins at $c=1$ in only 4/7 fresh layers, although with an exact transcoder input all 4 earlier Llama cells keep the ranking change. The frozen dose rule transferred from the first study beats the best post-hoc single method in 12/17 cells (71\%, CI 47--87\%)."
"TC is not the best predictor at $c=1$ even among methods without native access to the readout: ridge is significantly better in 6/17 fresh cells (35\%), and TC significantly beats all comparators in 7/17 (41\%)." Uwaga: drugie zdanie trzeba sformułować ostrożnie, bo ridge używa natywnych Δ FIT.
"With access to the MLP, a 4-point integrated-Jacobian (IG4) predictor beats TC at $c=1$ in 6/6 cells by one to two orders of magnitude (rel.\ RMS .002--.012 vs .10--.99), while a second-order Taylor term does not (1/6); computing the native change itself is cheaper than either. The transcoder's dose-range advantage is therefore an advantage over first-order Taylor, not over native-access methods."

**Wyniki:** nowa podsekcja „Prospective replication (B-WIDE2)” z tabelą z §1 (wszystkie/bez Llamy/Llama, Wilson + CI klastrowe)
oraz akapit „Stronger native comparators (B-NATCMP)” z tabelą z §2 i kolumną kosztu.
Zdanie o „pooled verdict at its threshold” zostaje dla B-WIDE. Do B-WIDE2 dopisać: „H-R is inconclusive at the preregistered 50\% lower-bound criterion (lower bound 47\%)”.

**Ograniczenia (dopisać):**
"B-WIDE2 reuses the B-WIDE records and five models; it is a replication on neighbouring layers, not an independent sample, and cell-level intervals are optimistic (model-cluster CI for R: 50--100\%)."
"The high-dose advantage of TC is layer-dependent within Llama-3.2 (3 of 7 fresh layers favour ridge or Taylor)."
"Wall-clock costs come from one CPU and single repetitions for IG/HVP; the claim that TC is useful applies only when $f$ or its Jacobian is unavailable or when a feature decomposition is required."

**Usunąć/osłabić:** każde sformułowanie typu „TC is preferable at large doses” bez dopisku „among first-order / no-native-access methods”.

### Przypis formalny (PREREG)
B-WIDE2: H-U WSPARTE (małe n); H-R, H-UT, H-P NIEROZSTRZYGNIĘTE; domknięcie Llamy 4/4 (zastrzeżenie usunięte).
B-NATCMP: H1, H2 WSPARTE (małe n); H3 NIEROZSTRZYGNIĘTE (bez Qwen ioi: OBALONE).

# PREREG B-NATCMP17 (26.11.2026) — IG4/IG8/HVP2 vs TC na WSZYSTKICH 17 testowalnych komórkach B-WIDE2

Etykieta: `TEST`. Decyzja C 26.11 (opcjonalne wzmocnienie artykułu B). Zamrożenie = commit + tag `freeze/B_natcmp17/20261126` (`FROZEN.json`).
Kod: `natcmp17.py` — wyłącznie konfiguracja; cała logika pomiaru, metod, kosztu i analizy = **zamrożony** `analysis/B_native_cmp_20261125/cmp.py`
(tag `freeze/B_natcmp/20261125`) **bez zmian**; strony, operator i zbieranie = zamrożony `analysis/B_wide2_20261125/bwide2.py` (tag `freeze/B_wide2/20261125`).
Prognozy: `PROGNOZY.json`. Czekacz: `tools/waiter_bnatcmp17.py` (klucz `bnatcmp17`).

## 1. Po co i dlaczego to NIE jest dobór
B-NATCMP porównał IG/HVP z TC na 6 komórkach B-WIDE wybranych z wiedzą o wynikach (najsilniejsza zmiana rankingu + kontrola negatywna):
IG4 < TC przy c=1 w 6/6. Recenzent może zarzucić dobór. Tu **z góry**: zbiór komórek = **wszystkie** komórki B-WIDE2 z `testable=True`
w `analysis/B_wide2_20261125/result_cells.json` (17 z 26 planowanych; bramka natywnego sygnału G2/G3 na TEST, zamrożona w B-WIDE2,
niezależna od IG/HVP). Żadna komórka nie jest dodawana ani usuwana po wynikach; nietestowalna Qwen3 L24 SVA i 8 par bez warstwy
pozostają poza zbiorem z definicji B-WIDE2. Rozszerzenie na pełny zbiór, nie selekcja. Zbiór jest rozłączny z 6 komórkami B-NATCMP (inne warstwy).
Ujawnienie: wyniki Taylor/TC/ridge/zero tych 17 komórek są znane (B-WIDE2, artykuł B Tab. B-WIDE2); **nowe są tylko IG4, IG8, HVP2 i koszty**.

## 2. Komórki (17; kolejność biegu: najwolniejszy model najpierw)
gemma-2-2b L20 capital, L20 pronoun, L24 capital; Llama-3.2-1B L11 capital, L11 pronoun, L11 sva, L12 capital, L12 sva, L15 ioi, L15 pronoun;
gemma-3-1b-pt L17 capital, L17 pronoun; Qwen3-0.6B L20 capital, L20 sva, L23 capital; gemma-3-270m L12 capital, L12 pronoun.
Rekordy, FIT/TEST (128/256), ridge (FIT), G1, G4 — jak B-WIDE/B-WIDE2 (zamrożone funkcje). Operator: z_c = z + c(z_d − z) na wejściu MLP
(Gemma, Qwen); **Llama: operator dokładny B-WIDE2** (Site3R: r_c = r + c(r_d − r) przed normą, wejście MLP = norm(r_c), TC dostaje dokładnie r_c).

## 3. Metody (z cmp.py, bez zmian)
Taylor 1. rzędu, IG-k (k=4, 8; reguła środkowa), HVP2 (J v + ½ vᵀHv), TC, ridge, zero; koszt teoretyczny i zmierzony (mediana 3 powtórzeń, 1 CPU,
OMP_NUM_THREADS=4). Jedyne dopasowanie wymuszone operatorem: dla Site3R funkcja całkowana/różniczkowana to f(r) = mlp(norm(r))
(ta sama, której używają zamrożone Site3R.f i Site3R.taylor); dla Gemma/Qwen `fn_of` z cmp.py bez zmian. Selftest sprawdza, że IG(k→∞) na tej
funkcji = natywna zmiana Site3R i że jej JVP = Site3R.taylor.

## 4. Hipotezy i kryteria (jak H1/H2/H3 B-NATCMP; procent z CI, zasada C)
Metryka rel_rms względem natywnej zmiany odczytu; kontrast sparowany per komórka, bootstrap blokowy B=4999, CI 95%; komórka TAK, gdy CI hi < 0.
Odsetek TAK wśród testowalnych (G2/G3 jak B-WIDE, przeliczone w tym biegu), przedział Wilsona 95%. **WSPARTE**: dolna granica ≥ 50%
(przy n=17: ≥ 13/17); **OBALONE**: górna < 50% (n=17: ≤ 4/17); inaczej **NIEROZSTRZYGNIĘTE**.
- **H1 (główna):** IG4 < TC przy c = 1. p = 0,95/komórkę.
- **H2:** IG8 < TC przy c = 1. p = 0,97.
- **H3:** HVP2 < TC przy c = 1. p = 0,25 (B-NATCMP: 1/6).
- Opisowo: IG4 < Taylor przy c=0,05; IG4/IG8 < TC przy c=2; IG4 < ridge przy c=1; Taylor < TC przy c=1; średni rel_rms po 6 dawkach; koszty; vec_rel.
- Czułość (z góry): bez Llamy (n=10; inny operator); osobno 7 komórek Llamy (rec. Opus M1: zamrożone cmp.analyze tego nie liczy — liczone po biegu z result.json['cells']: k = #(CI hi<0), klasa(k,7); wariant „bez Qwen ioi” z cmp.analyze jest tu tożsamy z głównym). Kontrola dodatkowa (L2): vec_rel IG8 ≤ Taylor przy c=0,05 dla Llamy. Koszt f dla Llamy obejmuje RMSNorm (L3). DOSES/GEMMA_TC pochodzą z pierwszej instancji modułów — ten sam zamrożony plik, bez wpływu (L1). Wariant GŁÓWNY = 17. Brier prognoz.
- Jeśli któraś komórka nie przejdzie G2/G3 w tym biegu (powinna — te same rekordy i operator), raport n<17 z jawną listą; N=17 w mianowniku planu.
Interpretacja z góry: H1 WSPARTE → zdanie B „IG4 bije TC przy pełnej łatce” przestaje opierać się na 6 wybranych komórkach (k/17 z CI);
H1 NIEROZSTRZYGNIĘTE/OBALONE → tekst B zawęża wniosek NATCMP do 6 komórek i raportuje k/17. Komórki dzielą 5 modeli i rekordy: CI optymistyczne.

## 5. Czas, pamięć, uruchomienie
B-NATCMP (6 komórek) trwał 62 min: gemma-2-2b ~19 min/komórkę, Llama ~18, Qwen ~8, gemma-3-1b ~7, 270m ~2. Tu: 3×19 + 7×18 + 3×8 + 2×7 + 2×2
≈ **225 min (~3,5–4 h)**. 102 jednostki (17×6 dawek), pilot 6 (pierwsza komórka gemma-2-2b, najwolniejsza: rzut ~5,4 h, zachowawczy).
Limit pilot_gate 5,5 h (rec. Opus M2; próg trybu B ×1,5 = 8,25 h; rzut z pilota ~5,4 h). Przy PILOT_OVER: aneks limitu, wznowienie z units/. RAM: ≥ 7 GiB wolne (gemma-2-2b), jeden ciężki krok naraz. Zapis atomowy po jednostce, wznowienie.
TC wszystkich 17 warstw już na dysku (B-WIDE2). Błąd G1/G4 zatrzymuje bieg.

## 6. Ograniczenia
Te same co B-NATCMP (jeden operator na rodzinę, ostatni token, IG po prostej od odbiorcy, czas ściany zależny od CPU); 17 komórek w 5 modelach
ze wspólnymi rekordami (nie niezależna próba); wyniki Taylor/TC znane; Llama na innym operatorze niż w B-NATCMP (dokładnym).

## 7. Recenzja przed zamrożeniem
`RECENZJA_OPUS.md` (świeży agent Opus): APPROVED, 0 BLOCKER/HIGH; M1, M2, L1–L3 PRZYJĘTE (wyżej).

# Pakiet dla Astry: IG4/IG8/HVP2 wobec transkodera na 17 komórkach replikacji (B-NATCMP17), 27.11.2026

## Co to jest
Zamrożone porównanie (PREREG.md, FROZEN.json, recenzja RECENZJA_OPUS.md) na wszystkich 17 komórkach replikacji B, bez selekcji na sile odwrócenia (odpowiedź na zarzut Sola o 6 wybranych komórkach). Bieg: 102/102 jednostki, niekompletne 0, nietestowalne 0 (przerwany raz przez PILOT_OVER, wznowiony z limitem 9 h — `_BNATCMP17_FAIL_pilotover_1814`, log.txt).

## Wynik (wg result.json — sprawdź)
- H1 IG4 < TC przy c=1: 17/17 = 100% (Wilson 81,6–100), przegrane 0.
- H2 IG8 < TC przy c=1: 17/17.
- H3 HVP2 < TC przy c=1: 5/17 = 29,4% (13,3–53,1) → nierozstrzygnięte.
- Czułość bez Qwen IOI: bez zmian; bez Llamy: IG4 10/10, HVP2 3/10.
- Mediana czasu [s]: native 0,25; Taylor 0,75; TC 2,95; IG4 3,19; IG8 6,21; HVP2 2,23. Prognozy i Brier: `prognozy`, `brier` w result.json.

## Pytania
1. Przelicz z units/ i result.json: liczniki, przedziały, sparowane przedziały per komórka; czy werdykty zgadzają się z regułą PREREG?
2. Zgodność wykonania z PREREG (komórki, dawki, rekordy, wznowienie po przerwie nie zmieniło jednostek — porównaj hashe/znaczniki).
3. Zakres poprawy IG4 względem TC (iloraz błędów) per komórka; czy 25–73× z 6 komórek się utrzymuje?
4. **Wypełnij zaślepkę B-NATCMP17 w `papers/B_v28_20261126/main.tex`** (akapit w §3.3 + ewentualnie wiersz w abstrakcie zamiast „six selected cells”), liczby dopisz do `verify_v28_numbers.py`; przebuduj (`build.py`), abstrakt ≤ 1920 znaków. Zaktualizuj też zdanie o koszcie (native najszybszy).
5. Co zmienia się w ograniczeniach (selekcja komórek przestaje być zarzutem dla H1)?

## Format
`analysis/B_natcmp17_20261126/RECENZJA_ASTRA_BNATCMP17.md` + zmiany w B opisane w `papers/B_v28_20261126/ZMIANY_NATCMP17.md`.

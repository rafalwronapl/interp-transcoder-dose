# Kontrola projektu i niezależna recenzja

Obowiązuje od 2026-10-20 na wyraźne zlecenie użytkownika. Cel: wykrywać błędy przed wydaniem obliczeń oraz przed przekazaniem wniosków. Prawidłowy wynik negatywny pozostaje dopuszczalnym i wartościowym wynikiem badania.

## Kolejność pracy

1. **Pytanie i możliwość rozstrzygnięcia.** Zapisać hipotezę, najbliższą literaturę, dokładną różnicę, falsyfikator, zakres i konkurencyjne wyjaśnienia. Dla każdego możliwego wyniku określić, czego się dowiemy. Wskazać wynik wymuszony architekturą, który nie może być dowodem naukowym.
2. **Kontrole bez wytrenowanego modelu.** Sprawdzić dane/tokenizację, budżet wszystkich wywołań (także naturalnych, capture, kontroli i rezerwy), kolejność operacji, kontrakt hooków, graf zależności i wznowienia. Dla uproszczonego obwodu każdy oceniany stan wewnętrzny musi być osiągalny ze źródła na właściwej pozycji, przed właściwą warstwą.
3. **Mały pilot techniczny/rozwojowy.** Rozdzielić sham, niezerową kontrolę dodatnią oraz ujemną. Sprawdzić wybrane rzeczywiste głowy, współdzielenie GQA i pozycje. Pilot ma ustalony limit i nie ogląda wyników testu. Z góry określić próg sygnału, zakres dawek i warunek zatrzymania. Nie przechodzić do dużej próby, gdy pozostało tylko mierzenie znanego zera lub z góry niemożliwego checkpointu.
4. **Niezależna recenzja przed dużym etapem.** Po wykonaniu poprzednich prac utworzyć snapshot. Osobny agent sprawdza konkretne źródła, dane, dowody i koszt, uruchamiając tanie testy. Autor usuwa błędy; po zmianach recenzent sprawdza nowy snapshot. Dopiero wtedy `research_checks launch` może uruchomić etap.
5. **Wykonanie z bramkami.** Stosować uprzednio ustalone reguły stop/continue. Po rozwojowym wyborze komponentów ponownie sprawdzić graf wybranego obwodu i czułość checkpointów. Zamrożenie planu przed wyborem nie zastępuje kontroli konkretnego wyniku wyboru. Każdy kolejny etap ma własny kontrakt; nie wolno uruchomić całego wieloetapowego programu na podstawie recenzji wstępnego etapu.
6. **Audyt i interpretacja.** Oddzielić poprawność liczenia, integralność wejść, adekwatność projektu oraz twierdzenie naukowe. Raportować liczebność niezależnych bloków, zakres znaków i podgrup, testy pominięte i rzeczywisty koszt. Wynik bramki naukowej `false` nie jest awarią techniczną.
7. **Niezależna recenzja końcowa.** Gdy implementacja, analiza i dokumenty są gotowe, uruchomić osobnego agenta, przekazać snapshot oraz zadanie z szablonu. Zamknąć istotne uwagi i zapisać receipt. Dopiero potem odpowiedź końcowa. Recenzent nie może nadać wynikom statusu „potwierdzone”, jeżeli nie były testowane.

## Co musi znaleźć się w dowodach przed dużym uruchomieniem

| Kategoria kontraktu | Wymagany dowód i pytanie recenzenta |
|---|---|
| `hooks` | Sham oraz niezerowa kontrola dodatnia i ujemna dla rzeczywiście wybranych miejsc. Czy zmiana trafia we właściwy tensor, głowę i pozycję? |
| `data` | Rzeczywista tokenizacja zdań, jednostki niezależności, rozdział fit/select/calibration/test, rejestr ekspozycji, kompletne hashe użytych wejść i rewizji modelu. Czy „świeże” dane nie były użyte do wyboru? |
| `pilot` | Jawne liczbowe progi efektu i błędu, czułość wymaganych checkpointów, adekwatność liczebności, ograniczony zakres lokalnego przybliżenia. Czy test ma szansę rozróżnić wyjaśnienia? |
| `accounting` | Pełny harmonogram wywołań i rezerwa, koszt prognozy vs bezpośredniego pomiaru, kontrola licznika w workerze, RAM/dysk, porównania z rozsądnymi prostymi metodami. Wyższy koszt może mieć cel poznawczy, ale nie wolno reklamować wtedy oszczędności. |
| `restart` | Wznowienie bez przepisywania zamrożonych timestampów, niezgodne żądanie nie korzysta z cache, uszkodzony lub niekompletny wynik nie uchodzi za pomiar. |

`gates` mogą sprawdzać konkretne liczby w JSON przez `ge`/`le` i dokładny typ/wartość przez `eq`. Pojedyncze `ok: true` nie zastępuje dowodu; recenzent ocenia program, który wyprodukował ten wynik. W szablonie trzeba wymienić rzeczywiste dowody, a nie skopiować fikcyjne pliki.

Dla symulatora obwodu wypełnić `circuits`. Pominięcie grafu jest dopuszczalne dla pracy bez takiego obwodu; powód w `structural_scope` musi zaakceptować recenzent. Kontrola `causal_decoder_output_clamping_v1` obsługuje wyłącznie gęstą uwagę przyczynową, normy/MLP działające osobno na pozycjach, residual oraz zamrożone wyjścia całych gałęzi. Nie obsługuje KV cache, okien uwagi, selektywnych przywróceń, ścieżek K/V/Q, CLT ani innych masek. Dla innych semantyk potrzebny jest sprawdzony adapter lub odrębny dowód strukturalny; nie wolno podać niezgodnej deklaracji. Osiągalność jest warunkiem koniecznym, nie dowodem wielkości efektu.

## Uruchomienie i recenzent

Szablony: `plans/templates/REVIEW_CONTRACT.json`, `CIRCUIT.json`, `REVIEW_TASK.md`. Szablon celowo nie przechodzi kontroli do czasu uzupełnienia rzeczywistych plików.

Z katalogu laboratorium:

```powershell
python -m research_checks check plans/NOWY_ETAP.contract.json
python -m research_checks snapshot plans/NOWY_ETAP.contract.json --phase pre_run --out analysis/NOWY_ETAP/pre_run_snapshot_v1.json
```

Następnie agent główny uruchamia osobnego agenta recenzenta ze świeżym kontekstem. Podaje tylko cel, zakres plików i dowody; nie narzuca pozytywnej oceny. Recenzent zapisuje JSON o polach:

```json
{
  "schema_version": 1,
  "snapshot_sha256": "DOKLADNY_HASH_ZE_SNAPSHOTU",
  "reviewer_id": "/root/RZECZYWISTY_AGENT_RECENZENT",
  "independent": true,
  "verdict": "approved",
  "topics_checked": ["design", "implementation", "data", "cost", "claims"],
  "findings": [],
  "limitations": "Konkretne granice wykonanej recenzji."
}
```

Uwagi mają pola `id`, `severity` (`blocker/high/medium/low`), `status` (`open/resolved/accepted`), `evidence`, `resolution`. Przy błędach wymagających poprawy recenzent wpisuje `verdict: changes_requested`. Uwagi blocker/high muszą być rozwiązane i ponownie sprawdzone; zaakceptowanie ich ryzyka nie otwiera bramki. Dla medium/low zapisać uzasadnioną dyspozycję: `resolved` lub `accepted` oraz niepuste `resolution`. Żadna uwaga `open` nie może pozostać w zatwierdzonej recenzji. Autor nie może wystawić sobie recenzji ani przepisać starej zgody na nowy hash.

```powershell
python -m research_checks verify --snapshot analysis/NOWY_ETAP/pre_run_snapshot_v1.json --review analysis/NOWY_ETAP/pre_run_review_v1.json
python -m research_checks launch --snapshot analysis/NOWY_ETAP/pre_run_snapshot_v1.json --review analysis/NOWY_ETAP/pre_run_review_v1.json
```

Długi worker uruchamiać ukrytym `Start-Process` z logami zgodnie z AGENTS.md, wywołując powyższy launcher. Nie uruchamiać starego entrypointu z pominięciem bramki. Launcher nie importuje workera przed weryfikacją; blokuje współbieżne uruchomienie przez własną blokadę. W rzeczywistym procesie potomnym `research_checks._worker` ponownie sprawdza snapshot i środowisko przed importem modułu eksperymentu. Flagi rodzica nie zawsze są dziedziczone: niezgodność blokuje start, zamiast uruchamiać np. kod z wyłączonymi assertami. Po twardej awarii sprawdzić proces i stan przed usunięciem osieroconej blokady; upływ czasu sam nie upoważnia do startu drugiego procesu.

Końcowy snapshot używa `--phase completion`; nie upoważnia do uruchamiania eksperymentu. Wynik naukowej bramki może w nim być negatywny, o ile raport prawidłowo to opisuje. Dla zmian narzędziowych użyć `kind: maintenance`, a `entrypoint/schedule/budget: null`. Nie tworzyć nowego numeru eksperymentu dla samych kontroli programu.

## Integralność i ograniczenia

- `tracked_files` obejmuje transytywne zależności importów, protokół, harmonogram, dane i pełne tożsamości modelu. `tracked_trees` śledzi dodania/usunięcia/zmiany plików w zadanych katalogach (bez `__pycache__` i `.pyc`). Nie dodawać tam katalogu bieżących wyników, który worker musi zapisywać. Nowe dane wyprodukowane w etapie stają się wejściami recenzji następnego etapu.
- Duże zbiory wejść deklarować w `input_manifests`: każdy plik ma postać `{"files": {"sciezka/wzgledem/laboratorium": "sha256"}}`. Kontrola weryfikuje treść każdego wskazanego pliku i włącza go do snapshotu. Samo przypięcie pliku zawierającego hashe nie wystarcza. Recenzent nadal sprawdza kompletność listy względem rzeczywistych odczytów; kod nie odgadnie pominiętej zależności.
- Zmiana dowodu lub kodu unieważnia recenzję. Nowe wersje snapshotu/recenzji zapisywać pod nowymi nazwami; nie nadpisywać.
- Snapshot obejmuje również ścieżkę i SHA256 interpretera, wersję/tryb Pythona oraz wersje zainstalowanych dystrybucji. Zmiana środowiska unieważnia zgodę. To wykrywa zwykłe aktualizacje, lecz nie zastępuje hashowania każdej biblioteki binarnej; model, dtype i backend muszą być przypięte w wejściach workera. Manifest musi obejmować także wykonywane lokalne `__init__.py` oraz pliki ledger i źródła analiz, na których opierają się raportowane liczby.
- `research_checks.persistence.immutable` publikuje niezmienny JSON i pozwala wznowić identyczne żądanie bez zmiany bajtów. `cached` wiąże wynik z całym żądaniem. Wywołujący musi objąć nim wszystkie zależności; funkcja nie odgadnie brakującego pliku.
- Launcher sprawdza harmonogram, nie zlicza potajemnie wywołań wewnątrz dowolnego workera. Worker musi wymuszać rzeczywisty budżet, zasoby i logować każde wywołanie; dowód należy do `accounting`.
- Jest to egzekwowana ścieżka pracy agenta i programu, nie system uprawnień OS ani kryptograficzne uwierzytelnianie tożsamości recenzenta. Osobę/agenta potwierdza rzeczywiste wywołanie narzędzia delegacji. Ręczne uruchomienie innych skryptów jest technicznie możliwe i nie stanowi recenzowanego wykonania.
- Nie ma gwarancji wykrycia wszystkich błędów ani powodzenia hipotezy. Przegląd wewnętrzny nie zastępuje zewnętrznej replikacji.

## Korekta praktyki po E023

Nie dobierać symulatora wyłącznie z komponentów o dużym warunkowym restore. To nie identyfikuje pełnej ścieżki ani jej wystarczalności. Mały efekt samego dopełnienia nie dowodzi addytywności; ocena uproszczenia wymaga osobnych wyników końcowych i wewnętrznych. Trafny znak nie zastępuje trafnej wielkości. Lokalny Taylor wymaga kontroli błędu na zaplanowanej dawce.

Nie korygować naukowo E023 po obejrzeniu jego testu. Najpierw wykrywać niemożliwą strukturę, potem mierzyć minimalny potrzebny etap. Nowe komponenty, większa ranga lub inne progi wymagają nowego, jawnego projektu z nowym identyfikatorem i nowym testem.

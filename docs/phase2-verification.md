# Faza 2 — kolekcja i kontrakt ETL

Implementacja: 2026-11-15. Konto skonfigurowane jako `calgoneq#EUNE`, platforma `eun1`, routing `europe`. Pula championów jest nadal przykładowa; nie wpływa na pobieranie całej prywatnej historii.

## Uruchamianie

```sh
uv run --locked python main.py history --limit 5
uv run --locked python main.py history
uv run --locked python main.py collect-meta --patch 16.22 --max-players 3 --matches-per-player 10 --max-matches 30 --timeline-limit 10
uv run --locked python main.py build-matrices --patch 16.22
```

`history` domyślnie rozpatruje do 500 najnowszych ID z 90 dni; po odrzuceniu remaków liczba poprawnych gier może być mniejsza. Zawsze ponownie rozwiązuje Riot ID przez ACCOUNT-V1, niezależnie od pola `puuid` w puli. Używa sekundy Unix w matchlist i ms w payloadzie; zamraża początek/koniec okna na czas paginacji. Opcjonalny reset wymaga strefy czasowej.

W jednym procesie można przekazać wspólną instancję `RiotAPI` do obu kolektorów. Polecenia API uruchamiaj kolejno: limiter jest współdzielony przez korutyny jednej instancji, nie przez niezależne procesy. Ctrl+C przerywa pracę; cache zapisuje każdy zakończony zasób, więc ponowne uruchomienie nie pobiera go drugi raz.

Limiter działa osobno per host: `eun1`/`euw1` i `europe` nie współdzielą liczników. Rezerwuje budżet przed żądaniem i uwzględnia nagłówki limitów oraz count, z domyślnym wykorzystaniem 90%. Odpowiedź 429 blokuje cały host na pełny Retry-After, także przy braku X-Rate-Limit-Type; brak poprawnego Retry-After daje zachowawcze 120 s. Żądania jednego hosta są celowo serializowane do odebrania nagłówków, żeby równoczesne żądania nie przekraczały nowo odkrytego limitu. 5xx/timeout mają ograniczony retry/backoff; 400/401/403 kończą polecenie. Przekierowania i proxy środowiskowe są wyłączone, TLS jest weryfikowany. Nie drukujemy klucza, request headers ani treści błędów API.

## Dane i wznowienie

- `data/raw/collector.sqlite`: kolejka z kluczem `(api_scope, match_id)` i niezależnymi statusami, liczbą prób oraz czasem retry dla szczegółów i timeline. Jedna instancja API deduplikuje także równoczesne odczyty tego samego zasobu.
- `data/raw/cache/<api_scope>/{match,timeline}/<match_id>.json.gz`: wspólny cache prywatny/globalny. Scope to skrót klucza, nie jego wartość; zmiana klucza nie miesza przestrzeni PUUID. Surowe timeline zachowują zdarzenia itemów, bez rekonstrukcji ekwipunku.
- `data/raw/private/my_games.parquet`: jeden wiersz na mecz/użytkownika, patch, czasy, champion/rola, wynik, statystyki, bieżący wiek i waga historii z półokresem 45 dni.
- `data/raw/private/my_timeline_features.parquet`: ten sam klucz, cechy @10/@15, faktyczny czas i odchylenie, role counterpart, flagi jakości i wersja ekstraktora.
- `data/raw/private/history_metadata.json`: okno, liczby, przyczyny odrzucenia i statusy timeline. Eksport dotyczy bieżącego limitu/okna, nie jest dopisywaniem do starego pliku. Uruchomienie `--limit 5` zastępuje eksport pięcioma grami, zachowując pełny cache.
- `data/raw/meta/patch=<patch>/games/*.parquet` i `timelines/*.parquet`: shardowane, deduplikowane rekordy 10 uczestników. `cohort.parquet` oraz `cohorts/` zachowują aktualną/historyczne obserwacje rangi przy pobraniu. `collection_metadata.json` ma flagę complete; przerwanie może zostawić poprawne częściowe shardy do wznowienia.

Pliki są zastępowane atomowo pojedynczo. Nie czytać zestawu podczas trwającego eksportu; nie jest to wieloplikowa transakcja. Dane prywatne i surowe pozostają poza Git. Nie ma odtwarzania historycznego MMR/rangi. Kohorta Master/GM/Challenger, opcjonalnie Diamond I, opisuje rangę zaobserwowaną przy pobraniu. Dobór graczy jest deterministyczny po hashu PUUID; uwzględnia też przeciwników/współgraczy, więc nie nazywamy każdego uczestnika historycznym Master+.

Globalna próbka timeline ma trwały limit per patch, także między uruchomieniami; istniejące sloty próbki z niedostępnym timeline można ponowić. W ramach odkrytych gier dobór używa stabilnego hasha match ID. Skład kohorty i kolejność odkrywania nadal wpływają na próbkę — nie jest to próba losowa całej populacji LoL.

## Definicje i brakujące dane

CS = minionsKilled + jungleMinionsKilled. GD = różnica totalGold, XPD = różnica xp; oba porównania z tego samego frame. Odrębny team GD sumuje komplet 10 uczestników. Counterpart to unikalna przeciwna teamPosition, z kontrolą duplikatów ról; nie jest to obserwacja faktycznego laningu po swapie.

Najbliższy frame musi mieścić się w tolerancji ±5000 ms. Zapisujemy jego timestamp i odchylenie. Gra zakończona przed progiem, brak frame, niepełne pola lub niejednoznaczny counterpart dają null. Brak timeline nie odrzuca meczu. 404 ma odroczony retry (1 h), inne błędy po wyczerpaniu retry — 120 s. @15 jest warunkowane dotrwaniem meczu do 15 min.

## Macierze i brak wycieku przyszłości

ETL korzysta z Polars LazyFrame. Wymaga kompletnego meczu oraz co najmniej 10 różnych czasów startu; mała próbka testowa nie jest podstawą wiarygodnej kalibracji. Wszystkie dane są filtrowane do jednego patcha. Kolejne bloki według czasu startu: 60% budowa macierzy, 20% uczenie wag, 10% kalibracja, 10% końcowy test. Identyczne czasy startu pozostają razem. Mecze przekraczające koniec swojego bloku są wykluczane, aby wynik nie pochodził z przyszłości względem następnego bloku.

`engine_cache.npz` zawiera tylko agregaty najstarszego bloku: N/wins, wygładzony WR/logit, P(role|champion), empiryczne damage shares/frontline/CC, pary przeciwne/sojusznicze z N i shrinkage, średnią/std/N GD@15, warunkowe WR/N w przedziałach długości oraz OTP skew/N. Indeks pary to `champion_index * 5 + role_index`; jawne kolejności zapisuje `metadata.json`. Brak wsparcia cechy ma NaN, nie wymyślone 0. N=0 bazowego WR wraca do prioru.

`evaluation_features.parquet` zawiera wyłącznie późniejsze bloki i zamrożone predyktory wyliczone na najstarszym bloku; `target_win` jest osobnym polem. Jawna lista predyktorów jest w metadata. Nie ma faktycznego GD@15 ani długości ocenianego meczu. `training_observations.parquet` zawiera dane obserwowane po grze i wymaga OOF przed ponownym użyciem do treningu; nie jest gotową tabelą wejściową live. `splits.parquet` dokumentuje przydziały i purge.

OTP wykorzystuje liczbę wcześniejszych, już zakończonych obserwacji `(puuid, champion, role)`; nie liczy bieżącej/przyszłej gry. Próg 10 oznacza doświadczenie widoczne w lokalnej próbce, nie całkowitą historię gracza. Brak grupy do porównania daje NaN. Warunkowy WR według długości jest opisem, nie dowodem przyczynowej krzywej siły. GD15 to na razie zamrożone oczekiwanie champion/rola; nie jest jeszcze modelem całego draftu.

Kalibrowane P(Win), hierarchiczny prywatny offset, łączenie cech eksperckich kompozycji i dokładny scoring draftu należą do Faz 3/5. Wagi historii w prywatnym eksporcie są opisem na dzień pobrania; do treningu trzeba je przeliczyć względem daty ocenianej gry, nigdy użyć obecnych wag wstecz.

## Walidacja

Testy obejmują limity aplikacji/metod/Retry-After, izolację hostów, paginację, cache i niezależne statusy, błędy autoryzacji, deduplikację żądań, remaki/patche/czasy, null w timeline, stabilność macierzy przy zmianach przyszłych wyników i brak przyszłej wiedzy o doświadczeniu.

Źródła kontraktów: [Riot rate limiting i błędy](https://developer.riotgames.com/docs/portal#web-apis_rate-limiting), [MATCH-V5](https://developer.riotgames.com/apis#match-v5), [ACCOUNT-V1](https://developer.riotgames.com/apis#account-v1), [LEAGUE-V4](https://developer.riotgames.com/apis#league-v4). Schematy i limity są dodatkowo sprawdzane na rzeczywistych odpowiedziach; testy jednostkowe nie wymagają klucza ani sieci.

Weryfikacja offline na rzeczywistym cache prywatnym: 84 kompletne mecze z patcha 16.19 (wszyscy uczestnicy), macierze dla 138 championów, podział 50/17/8/9 meczów i brak overlapów; czas budowy około 0,15 s na tym Macu. To test techniczny ETL na historii gracza, nie reprezentatywna próba globalnej mety. Dziewięć prywatnych gier 16.22 zostało poprawnie odrzuconych jako za mało do czterech bloków.

Pełny test prywatny na żywym API (`calgoneq#EUNE`, 2026-11-15): 202 ID w oknie 90 dni, 198 kwalifikujących się gier, 4 remaki odrzucone, 198 dostępnych timeline’ów. Oba eksporty mają 198 unikalnych kluczy i łączą się 1:1. CS@10 jest dostępne dla wszystkich; dla dwóch gier pola @15 są null. Pierwsze pobranie pięciu gier wykorzystano jako cache w pełnym przebiegu. Pełny przebieg wykonał 397 żądań API, bez ujawnienia klucza.

Końcowy test globalny na żywym API: 3 graczy z kohorty EUNE, 30 unikalnych ID, 11 gier zakwalifikowanych do patcha 16.22, 16 odrzuconych z powodu patcha i 3 remaki; pobrano 10 timeline’ów, łącznie 47 żądań API. `main.py build-matrices --patch 16.22` wygenerował artefakt dla 46 championów (19 tablic, 12 263 bajty), z 6/2/1/2 meczami w czterech blokach i 50 obserwacjami GD@15 w najstarszym bloku. Plik `evaluation_features.parquet` ma 50 wierszy. Jest to próbka do weryfikacji działania pipeline, nie próba wystarczająca do wiarygodnych rekomendacji ani kalibracji.

Końcowy zestaw: **132 testy przechodzą**; `main.py check` potwierdza importy wszystkich bibliotek i konfigurację EUNE/europe, a `uv lock --check` zgodność lockfile. Native runtime/LCU na Windows pozostaje do weryfikacji na PC zgodnie z dokumentem Fazy 1.

## Nocna kolekcja (zaktualizowana przed Fazą 3)

Jedna komenda, niezależna od katalogu roboczego terminala:

```sh
caffeinate -i uv run --locked --project /Users/calgoneq/Downloads/League python /Users/calgoneq/Downloads/League/main.py collect-meta --patch 16.22 --target-games 12000 --max-matches 18000 --max-players 1200 --matches-per-player 30 --history-days 14 --include-diamond --diamond-pages 10 --timeline-limit 2500
```

Cel to 12 000 zaakceptowanych gier tego patcha łącznie z już zapisanymi. Budżet odkrywania obejmuje najwyżej 18 000 ID, 1200 graczy i 10 stron Diamond I, obok Master/GM/Challenger. `--history-days 14` dotyczy tylko mety; prywatne 90 dni pozostaje bez zmian. Dostępna kohorta, duplikaty i odrzucone patche mogą uniemożliwić osiągnięcie celu — raport zawiera `accepted_total` oraz `target_reached`. Limiter z 90% wykorzystaniem daje orientacyjnie 6–9 godzin dla takiego budżetu; opóźnienia/retry mogą wydłużyć czas.

`caffeinate -i` zapobiega uśpieniu Maca wskutek bezczynności na czas polecenia; pozostaw działający terminal. Uruchamiaj tylko jeden kolektor Riot API naraz. Ctrl+C zapisuje bieżącą paczkę Parquet przez finally; każdy zakończony zasób jest już w cache, a ID są w SQLite od etapu odkrywania. Ponów tę samą komendę, aby wykorzystać zapisane dane. Listowanie graczy/meczów może się powtórzyć, ale kompletne match/timeline nie są pobierane ponownie. Nawet awaryjne zamknięcie zachowuje atomowo ukończony cache; niezapisany Parquet można z niego odtworzyć.

Po zakończeniu kolekcji uruchom `uv run --locked python main.py build-matrices --patch 16.22`, aby odświeżyć artefakt. Nie buduj macierzy w trakcie nadpisywania shardów.


## Aktualizacja wieloregionalna — 2026-11-16

Komenda 12 000 powyżej opisuje poprzedni przebieg. Aktualna komenda 40 000, zasady wznowienia, podział EU/NA/KR i wyniki testów są w [raporcie wieloregionalnym](multiregion-verification-2026-11-16.md). `--max-matches` jest teraz limitem prób per klaster, `--max-players` limitem seedów per platforma; `--timeline-limit` nadal dotyczy całego patcha. Dodanie `--dry-run` do komendy daje wyłącznie lokalny odczyt bez żądań API.

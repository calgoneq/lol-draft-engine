# Rozszerzenie kolektora i pula Xayah — 2026-11-16

## Wykonane i niewykonane operacje

Nie uruchomiono zbierania danych Riot ani nowego treningu na rzeczywistym holdoucie. Sprawdzono publiczną dokumentację Riot, testy z MockTransport, lokalny `--dry-run`, migrację istniejących plików, benchmark i replay. Jednostkowy pytest blokuje połączenia socket.

Lokalna migracja dodała `platform` i `region` do 257 shardów Parquet oraz `platform` do SQLite. Porównanie ramek przed/po potwierdziło identyczność wszystkich wcześniejszych wartości i kolejności wierszy. Zachowano **12 000 meczów**, **2500 próbek timeline** i **17 827 wpisów kolejki**. Faktyczne platformy z prefiksów MATCH-V5: **11 909 EUN1, 91 EUW1**. Pochodzenie meczu nie jest utożsamiane z platformą konta użytego do discovery. Prywatna historia i aktualne artefakty Fazy 5 nie zostały przebudowane.

## Kolektor

- Jeden `RiotAPI`/AsyncClient i słownik limiterów dla procesu. MATCH-V5 z EUNE/EUW trafia do tego samego hosta i **tej samej instancji `europe`**. `americas` i `asia` mają niezależne limitery oraz równoległe zadania. LEAGUE-V4 zachowuje osobne limitery platformowe. Nagłówki app/method i `Retry-After` nadal sterują limitem; wykorzystanie domyślne 90%.
- Zadania discovery EUNE i EUW także współbieżne, ale nie zwiększają wspólnego budżetu MATCH-V5. Trwała kolejka `(scope, patch, match_id)`, cache po match ID i rezerwacje w locie usuwają duplikaty między seedami. Ranking kohorty nie jest datowany wstecz.
- `--target-games` oznacza **łączną liczbę** gier patcha, razem z wcześniej zapisanymi. `--max-matches` ogranicza próby szczegółów meczu **na klaster na uruchomienie**, `--max-players` liczbę seedów **na platformę**, `--matches-per-player` wielkość historii pojedynczego seeda. `--diamond-pages` dotyczy stron Diamond I na platformę.
- `--timeline-limit` to **łączny trwały limit patcha**, dodatkowo ograniczony przez `collector.timeline_subsample_size`. Przy 6000 i istniejących 2500 można wybrać maksymalnie 3500 nowych meczów. Nowe miejsca rozdzielane są między aktywne klastry, stare próbki pozostają. Selekcja używa hasha w obrębie odkrywanych paczek; to trwała próbka warstwowa, **nie dowód losowości całego przyszłego zbioru**. Budżet obejmuje też wybrane mecze z niedostępnym timeline’em.
- Pliki są zapisywane atomowo partiami. `Ctrl+C` anuluje i dołącza zadania, opróżnia bufory, zapisuje `complete=false` i zamyka SQLite. Przy awarii procesu surowy cache pozwala odtworzyć brakujące eksporty. Wybrane, niedokończone timeline’y naprawiane są przy wznowieniu. Globalny cel nie jest przekraczany przez równoczesne odpowiedzi; już pobrana nadmiarowa odpowiedź pozostaje w cache.
- Blokada systemowa `meta-writer.lock` zapobiega uruchomieniu dwóch kolektorów zapisujących te same shardy. Jest zwalniana przez system przy zakończeniu procesu. Mechanizm Windows jest zaimplementowany, lecz test systemowy wykonano na Macu.
- Nie uruchamiać dodatkowego kolektora historii/mety z tym samym kluczem równocześnie: limitery w pamięci nie koordynują innych procesów. Różny katalog danych nie daje dodatkowego budżetu API.

Zasady limitowania: [Riot — rate limiting](https://developer.riotgames.com/docs/portal#web-apis_rate-limiting). Trzy klastry pozwalają wykorzystać niezależne budżety; nagłówki odpowiedzi pozostają źródłem rzeczywistego limitu.

## Jedna komenda na noc

```sh
caffeinate -i uv run --locked --project /Users/calgoneq/Downloads/League python -u /Users/calgoneq/Downloads/League/main.py collect-meta --patch 16.22 --platforms eun1 euw1 na1 kr --target-games 40000 --max-matches 50000 --max-players 2500 --matches-per-player 50 --history-days 14 --include-diamond --diamond-pages 12 --timeline-limit 6000
```

Można uruchomić z dowolnego katalogu. Cel to 40 000 łącznie, czyli około 28 000 dodatkowych meczów. `Ctrl+C` i ponowne uruchomienie identycznej komendy wznawia pracę. Pozostaw Maca z otwartą pokrywą; `caffeinate -i` blokuje bezczynny sen, nie zamknięcie pokrywy. Weryfikacja offline tej komendy z dodatkowym `--dry-run` wykazała 12 000 istniejących gier, 2500 próbek i 0 zapytań sieciowych.

Przy 90% budżetu trzy klastry dają teoretycznie około 8100 żądań regionalnych/h. 28 000 dodatkowych meczów i 3500 timeline’ów to dolna granica około 3,9 h samych tych żądań; discovery, odrzucenia, nierówny napływ gier, opóźnienia i retry wydłużają ten czas. Planować raczej całą noc (orientacyjnie 6–10 h), bez gwarancji celu: skończona kohorta lub limity prób mogą zakończyć przebieg wcześniej. Raport podaje `target_reached` i postęp per klaster.

## Regionalny ETL i kolejna Faza 5

Nowe artefakty mają **schema 4**; runtime nadal odczytuje istniejące schema 3.

- Jedna chronologia UTC wszystkich regionów, całe mecze i purge przecinających granice; wszystkie agregaty wyłącznie w `matrix_train`.
- `side_bias`, `popularity_games`, role priors/flex, PR i popyt do banów pochodzą z **EUN1+EUW1**. Jeśli EU nie występuje w treningu: NA1, potem dostępne regiony. Ban rate korzysta z tej samej regionalnej części treningu. Kryterium wyboru regionu nie zagląda do późniejszych bloków.
- Siła champion/rola, macierze ally/opponent, cechy, GD@15 i obserwowane OTP używają całej puli. `training_n` nadal oznacza globalne wsparcie, a nie europejski PR. TUI pokazuje źródło PR w legendzie.
- Wagi względne próbek do LR i LightGBM: EU **1,0**, NA **0,6**, KR/JP **0,35**, pozostałe **0,25**. Są edytowalne w `[ml]` i zamrażane w protokole przed testem. To początkowa polityka transferu, nie parametry zoptymalizowane na wynikach testowych. Wagi są normalizowane wewnątrz każdego chronologicznego fitu, również OOF; późniejsze proporcje regionów nie zmieniają wcześniejszych predykcji.
- Osobna kalibracja sigmoidowa używa EU, jeśli są dostępne. Finalne bramki dla europejskiego użytkownika wymagają co najmniej **500 testowych gier EU**; pooled wynik NA/KR nie może sam włączyć ML/Dodge. Raport zawiera pooled metryki, metryki platform i europejskie wyniki bramki. Próg poprawy i przedziały bootstrap pozostają obowiązujące. Runtime nie certyfikuje modelu EU na platformie poza EU.
- Większa baza nie gwarantuje przyjęcia LightGBM. Nie zmieniono obecnie aktywnych wag ani decyzji `ml.enabled=false` / `dodge_enabled=false`.

**Nowy test musi być późniejszy niż poprzednio ocenione dane.** `build-matrices` nie nadpisze katalogu zawierającego `phase5/report.json`. Przy budowie do nowego katalogu CLI domyślnie odczytuje koniec testu z istniejącego `data/artifacts/16.22/phase5/model.json`; `--previous-artifact` pozwala wskazać ostatni oceniony eksperyment. Nowy test zaczyna się nie wcześniej niż po jego końcu oraz po czasowym progu 90%. Jeśli brakuje późniejszych gier, budowa odmawia — dodanie 30 tys. starszych gier z innych regionów nie tworzy nowego testu. Poprzednio znane mecze mogą wejść do wcześniejszych bloków uczenia, ale nie udawać nowego holdoutu. Nie wykonano teraz nowego treningu.

## Bany i wydajność

`DraftState.bans_open` steruje Panelem 2. W `BAN_PICK` wystarczy nieukończona akcja banu, także między aktywnymi turami (`isInProgress=false`). Ukończenie wszystkich akcji kończy panel banów; pominięty ban (`championId=0`) jest poprawnie traktowany jako ukończona akcja. Nie liczymy do dziesięciu niezerowych banów. `FINALIZATION` zamyka panel.

Dawnych dwóch skoków >50 ms nie można przypisać konkretnej przyczynie bez ówczesnego profilu. Nowy pomiar 1000 cykli nie odtworzył problemu; callback GC zmierzył łącznie poniżej 0,2 ms na cały przebieg, więc nie ma podstaw do wyłączania GC. Benchmark zapisuje dla przyszłych wolnych cykli czas wall, CPU i GC.

cProfile wskazał koszt budowania bogatych słowników wszystkich kandydatów w `_rank`, mimo używania Top 3/5. Obliczenia NumPy nadal obejmują wszystkich; teraz materializowane są tylko wymagane rekordy. Pick Regret i pełne zapytania nadal mogą otrzymać cały ranking. Test porównuje identyczne wyniki Top-k.

| Rola | Mediana przed → po, ms | P95 po, ms | Maksimum po, ms |
|---|---:|---:|---:|
| BOTTOM | 13,364 → 10,057 | 13,775 | 16,457 |
| TOP | 12,245 → 9,081 | 9,313 | 10,238 |
| MIDDLE | 12,399 → 9,178 | 9,397 | 11,046 |
| JUNGLE | 12,435 → 9,120 | 9,271 | 9,510 |
| UTILITY | 12,615 → 9,095 | 9,541 | 11,601 |

200 iteracji na rolę, bez bootstrapu/I/O/Rich. Zero przekroczeń 50 ms w obu nowych przebiegach; nie jest to gwarancja każdego cyklu. Nie wyłączono GC ani walidacji i nie przybliżano Shapleya.

## Xayah i Wildcard

`my_pool.json`: wyłącznie **Xayah**, przypięta, komfort 1. Usunięcie Jinx/Kai’Sy z mainów nie usuwa ich historycznych gier ani prywatnych estymat.

- Xayah dostępna: główna rekomendacja Xayah, do **2 Wildcardów** tylko przy co najmniej **+3 pp** wobec jej porównywalnej prognozy.
- Xayah zbanowana/zajęta: do **5** dostępnych kandydatów Wildcard bez wymogu +3 pp. Jeśli filtr wsparcia/prostoty/OTP przepuszcza mniej, lista jest krótsza; nie uzupełniamy jej trudnymi pickami.
- Biała lista: **Sivir, Miss Fortune, Ashe, Jhin, Caitlyn, Varus, Jinx**. Jinx jest alternatywą, nie mainem. Caitlyn/Varus pozostają przy bardziej ostrożnej ocenie złożoności 5; ich wysoki skill ceiling nie oznacza zakazu podstawowego planu gry. Jinx otrzymuje ręczną ocenę 4.
- Kog’Maw i Kai’Sa pozostają poza konserwatywnym fallbackiem: moja ocena uwzględnia odpowiednio wymagania pozycjonowania/kitingu i zależność od ochrony oraz wybór wejścia/ewolucji/buildów. To polityka bezpieczeństwa dla niewyćwiczonej postaci, nie ranking ich siły. Riot opisuje wszystkie trzy jako „Medium”, więc sama oficjalna etykieta nie rozstrzyga tego wyboru: [Jinx](https://www.leagueoflegends.com/en-us/champions/jinx/), [Kog’Maw](https://www.leagueoflegends.com/en-us/champions/kogmaw/), [Kai’Sa](https://www.leagueoflegends.com/en-us/champions/kaisa/).
- `wildcard_min_pool_options=1`, `wildcard_max_options=2`, `wildcard_depleted_options=5`. BanValue automatycznie używa nowej osobistej puli — ochrony synergii z Xayah.

## Testy

**188 passed**, cały pytest bez sieci. Obejmuje równoległe regiony, współdzielenie EU i izolację 429, deduplikację EUNE/EUW, zachowanie starych danych, trwały limit timeline, przerwanie/wznowienie, blokadę drugiego procesu, brak sieci i zapisów w dry-run, priorytet EU w ETL, ochronę znanego holdoutu, regionalne wagi i OOF, bramkę EU, banowanie w BAN_PICK i Wildcard Top 5.

Przeszedł `dashboard --replay` z `swaps.json` oraz osobny przypadek Xayah zbanowanej w `BAN_PICK`, w układzie 160×50. Test prawdziwego LCU/Vanguard na Windows pozostaje do wykonania na PC.

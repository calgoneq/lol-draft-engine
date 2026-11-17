# Faza 4 i poprawki silnika — 2026-11-16

Raport historyczny sprzed treningu. Aktualną hierarchię, kalibrację, BanValue i bramki ML/Dodge opisuje [Faza 5](phase5-verification.md).

## Uruchamianie

Z katalogu projektu, bez klienta gry i bez nowych zapytań Riot API:

```sh
uv run --locked python main.py dashboard --replay tests/fixtures/lcu/swaps.json --role BOTTOM --interval 1
uv run --locked python main.py dashboard --replay tests/fixtures/lcu/swaps.json --role MIDDLE --interval 1
```

Pełny układ 2×2: minimum 132×42 znaków, zalecane 160×50. W mniejszym terminalu panele są ułożone pionowo; podczas animowanego replayu może być widoczna tylko część, a końcowy widok pozostaje w terminalu. Zwiększ okno przed uruchomieniem. `--interval 0` odtwarza bez pauz, `--once` wyświetla pierwszy snapshot i kończy. Replay przyjmuje też anonimowe capture’y JSONL z Fazy 1. Override `--role` jest dostępny wyłącznie w replayu; nie jest dowodem roli w prawdziwym lobby.

Na PC z uruchomionym klientem:

```sh
uv run --locked python main.py dashboard
```

`Ctrl+C` zamyka Live i połączenie LCU. `dashboard --once` służy do pojedynczej diagnostyki; na Macu bez klienta poprawnie wyświetla oczekiwanie na LoL. Wszystkie wywołania LCU są nadal GET-only, z dotychczasowego konektora. Dashboard niczego nie wybiera ani nie banuje.

## Cztery panele

1. Stan połączenia/gameflow/draftu, strona i rola, liczba locków, `P(win)` z oznaczeniem **NIEKALIBROWANE**, wygładzone GD@15 i n timeline’ów oraz alerty. Pusty draft opisuje tylko prior strony. Alarm Dodge pozostaje wyłączony przed Fazą 5.
2. Główna pula / Auto-Fill Safe; podczas banów i planowania również ranking banów 0–10. Osobna sekcja Wildcard ma własny powód pokazania i różnicę w pp. Utility nie jest procentem wygranej. Po locku ranking jest opisany jako porównanie, nie dostępna akcja.
3. Top 3 dla otwartych slotów obu zespołów. P(win) przy wrogich propozycjach jest z perspektywy przeciwnika. Flex pokazuje do dwóch najbardziej prawdopodobnych ról dla każdego zablokowanego wroga; wspólny solver nadal pilnuje unikalnych ról.
4. Dziesięć wierszy: bieżący champion, φ Shapleya w logitach, Marginal Shift w pp i Pick Regret w utility. Osobna kolumna pierwotnego championa wiąże Δ/Regret z rzeczywistym obserwowanym lockiem; swap nie przepisuje decyzji. Brak historii/roli/porównywalnego picka to `—`, nie zero. Suma φ plus baseline nadal daje bieżący logit.

Neutralny licznik w rogu obejmuje tylko starty ranked queue 420 zaobserwowane w `InProgress` podczas działania aplikacji. Draft/dodge/ponowne połączenie nie dodają gier; inne kolejki też nie. Po zaobserwowanym końcu gry i co najmniej godzinnej przerwie kolejny ranked zaczyna nową sesję. Czas jest czasem obserwacji, nie pomiarem całej aktywności gracza. Replay jest jawnie oznaczony i niczego nie zapisuje do prywatnej historii.

## Przerysowania

`Dashboard.consume` porównuje semantyczny hash stanu (bez counter i zegara), status połączenia, gameflow oraz identyfikator gry. Duplikat nie uruchamia analizy ani odświeżenia. Zmiana połączenia usuwa stare prognozy; powrót odtwarza aktualny stan. Rich działa z `auto_refresh=False`, a `refresh=True` jest wywoływane tylko po zmianie. Nie ma animacji ani osobnego tykania licznika. [Dokumentacja Rich Live](https://rich.readthedocs.io/en/stable/live.html) opisuje ten tryb ręcznego odświeżania. Zamknięcie Live pozostawia ostatnią klatkę w terminalu.

## Poprawki matematyczne

### Niepełny draft i małe koalicje

Kara skrajnego AD/AP używa `sum(damage_share)/5`, nie średniej po już wybranych postaciach. Jeden lub dwa ADC nie tworzą więc „Full AD” w pustych slotach ani w koalicjach Shapleya. Przy pełnych pięciu postaciach wzór jest identyczny z poprzednim. Pozostałe kary mają własne definicje i nie zostały przy tej zmianie wyłączone.

### Prior prywatnego matchupu

Prior pary to `sigmoid(base[own] - base[enemy] + W[role,role] * opponent_delta + champion_offset)`. Posterior Beta wyznacza resztkę względem tego prioru; model dodaje ją raz. Loader przekazuje te same wagi par ról do Bayesa i modelu. Zmiana przekątnej wag po zbudowaniu prywatnego posterioru wymaga jego przeliczenia — niespójne wagi są odrzucane. Wszystkie 198 kwalifikujących się gier nadal wchodzą do Bayesa; nie dodano filtra bieżącego patcha.

### Wygładzanie strony

W najstarszym bloku Blue wygrało **3415 z 7188 meczów**, czyli **47,5097%**; stary logit `−0,09969295` był jedyną składową pustego lobby. To statystyka wyselekcjonowanej kohorty, nie dowód czystego efektu strony ani dowód, że cała różnica jest szumem.

Przyjęty jawny konserwatywny prior to `side_prior_matches=20000`, skupiony na 50%:

```text
p_blue = (blue_wins + 0.5 * prior_matches) / (matches + prior_matches)
side_bias_logit = logit(p_blue)
```

Liczymy jedną obserwację na mecz, nie pięć skorelowanych wierszy Blue. Nowy pusty draft Blue ma **49,3416%**, logit **−0,02633667**; Red jest symetryczny. Metadane zachowują raw WR/logit, wins/N, prior i posterior. Masa prioru jest parametrem do późniejszej walidacji, a nie dopasowaniem na holdoucie. Bias nadal trafia do osobnego baseline Shapleya.

### Wygładzanie GD@15

`gd15_expected = gd15_mean * n/(n + gd15_prior_observations)`, domyślnie prior 20 obserwacji ku 0. `n` liczy tylko niepuste GD@15 w najstarszym bloku treningowym. Surowe `gd15_mean`, `gd15_std` i `gd15_n` pozostają w NPZ. Brak pomiaru daje NaN/null, nie 0g. Rzadki pojedynczy pomiar jest tłumiony znacznie silniej niż setki obserwacji.

`evaluation_features.parquet` i loader silnika korzystają z tego samego `gd15_expected`; nie wygładzamy drugi raz w runtime. Wyświetlanie zaokrągla do `+62g`, `-240g`, `0g` lub `—`. n informuje o wsparciu; nie jest gwarancją dokładności prognozy.

Artefakty mają teraz `schema_version=2`. Lokalne 12 000 meczów / 2500 timeline’ów zostało przebudowane; podział 7188/2377/1176/1200 i 59 purge pozostaje ten sam. Starszy loader-contract jest odrzucany z instrukcją przebudowy. Po zmianie priorów w settings:

```sh
uv run --locked python main.py build-matrices --patch 16.22
```

## Wildcard

Główna pula nie zmienia się: pinned Xayah/Jinx/Kai’Sa, z dotychczasowym gate aktywności. `config/offrole_safety.json` ma oddzielną listę BOTTOM: Jhin, Ashe, Miss Fortune, Caitlyn, Sivir, Varus. To edytowalna ocena prostoty mechanicznej, nie pomiar skill floor. Brak na liście, wysoka trudność, zbyt małe wsparcie Master+ i wiarygodnie wysoki OTP skew nadal wykluczają kandydata; bany i locki również.

Ustawienia:

```toml
wildcard_enabled = true
wildcard_min_p_win_gain = 0.03
wildcard_min_pool_options = 2
wildcard_max_options = 2
```

Wildcard jest wyłącznie dla lokalnego BOTTOM przy primary_role BOTTOM, przed własnym lockiem, poza wszystkimi wpisami osobistej puli. Pokazuje najwyżej dwie opcje, gdy ich `p_win` przekracza **najwyższe p_win** dostępnego picka z puli o co najmniej próg, albo gdy dostępnych opcji z puli jest mniej niż limit. Nie porównuje utility z prawdopodobieństwem. Przy wyczerpanej puli opcja może mieć ujemną różnicę i jest tak pokazana. Przy nieznanej stronie nie testujemy progu nieznanego `p_win`; możliwy pozostaje fallback z powodu małej puli.

Przy otwartej roli przeciwnika Wildcard i pula używają tej samej definicji oczekiwanej odpowiedzi `demand × softmax(counter_delta)`, z usunięciem niemożliwego lustra tego samego championa. Nie porównujemy prognozy po kontrpicku z prognozą przeciw pustemu slotowi. Dla Wildcard nie liczymy CVaR; ten pozostaje tylko dla osobistej puli. Próg 3 pp dotyczy **niekalibrowanego** modelu do czasu Fazy 5 i nie oznacza statystycznie potwierdzonej przewagi.

Na obecnej bazie wszystkie sześć ADC przechodzi filtry wsparcia przed banami. W kontrolnym pustym lobby z banami Xayah/Jinx główna lista zawierała tylko Kai’Sę; Wildcard pokazał Miss Fortune i Sivir. Z pełną pulą ten sam pusty draft nie spełniał progu Wildcard.

## Weryfikacja

`uv run --locked pytest -q`: **161 passed**. Pokrycie obejmuje wcześniejsze fazy oraz:

- brak kary AD/AP w małych koalicjach i zachowanie wzoru pełnego składu;
- zgodność posterioru prywatnego z siłą przeciwnika i niestandardową wagą roli;
- licznik meczów strony, GD shrinkage i spójność eksport/runtime bez podwójnego tłumienia;
- brak wpływu zmienionych wyników i timeline’ów holdoutu na treningowe artefakty;
- próg Wildcard, małą/pustą pulę, filtry bezpieczeństwa, bany, nieznaną stronę i własny lock;
- brak dodatkowej analizy/refresh dla duplikatu/counter, utratę i powrót LCU, zamknięcie Live przy anulowaniu;
- cztery panele, formaty liczb, oryginalne locki po swapach oraz neutralne zliczanie sesji.

Sprawdzone ręcznie: pełny replay BOTTOM, podgląd 160×50, wyczerpana pula z Wildcard w 132×42, układ pionowy oraz live `--once` bez klienta na Macu. Test prawdziwego Custom Draft / SoloQ na Windows/Vanguard nadal wymaga PC.

50 iteracji po rozgrzewce, 173 championów, pełny `Simulator.analyze` z Wildcard, CVaR puli, banami, 10 slotami i Shapleyem 1024. Bootstrap i renderowanie Rich poza pomiarem:

| Rola | Mediana ms | P95 ms | Max ms |
|---|---:|---:|---:|
| BOTTOM | 17,454 | 18,316 | 18,695 |
| TOP | 12,656 | 12,858 | 13,056 |
| MIDDLE | 12,776 | 12,891 | 12,993 |
| JUNGLE | 13,131 | 13,871 | 14,796 |
| UTILITY | 15,244 | 18,476 | 19,106 |

Budżet 40–50 ms pozostaje spełniony na tym Macu. Model nadal jest niekalibrowany; walidacja jakości P(win) i użyteczności progów należy do Fazy 5.

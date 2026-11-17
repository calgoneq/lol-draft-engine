# Check LCU i krótkie uzasadnienia — 2026-11-16

Zrealizowano tylko dwa uzgodnione dodatki i doprecyzowanie limitu kolektora. Nie uruchomiono pobierania Riot API, rzeczywistego LCU ani nowego treningu.

## Limit na noc

`stats[region]['processed']` zaczyna się od zera przy każdym uruchomieniu. `max_matches` ogranicza próby przetwarzania **per klaster**; EUNE i EUW współdzielą ten licznik. Zaakceptowane wcześniej mecze są pomijane przed inkrementacją. Nowe odrzuty, niedostępne mecze i próby odtworzenia niewyeksportowanego cache mogą zużywać limit. Limit nie jest liczbą łącznie zapisanych gier ani wszystkich żądań API.

24000 dawało do 72000 prób dla trzech klastrów, nie globalne 24000. Finalnie przyjęto większy zapas **50000 na klaster na uruchomienie**. `target_games=40000` nadal zatrzymuje pracę po osiągnięciu 40000 zapisanych meczów łącznie ze starymi 12000. Wyczerpanie seedów, liczby gier gracza lub dostępnej historii nadal może ograniczyć wynik; sam większy limit nie gwarantuje 40000.

```sh
caffeinate -i uv run --locked --project /Users/calgoneq/Downloads/League python -u /Users/calgoneq/Downloads/League/main.py collect-meta --patch 16.22 --platforms eun1 euw1 na1 kr --target-games 40000 --max-matches 50000 --max-players 2500 --matches-per-player 50 --history-days 14 --include-diamond --diamond-pages 12 --timeline-limit 6000
```

## Check LCU

Na Windowsie, po uruchomieniu i zalogowaniu klienta:

```sh
uv run --locked python main.py check-lcu
```

Opcjonalne `--artifact-dir` wskazuje inny, kompletny artefakt. `--offline` sprawdza wyłącznie lokalne pliki i konfigurację CA; nie skanuje procesów, nie otwiera socketów i jawnie **nie potwierdza gotowości klienta**.

Sprawdzenia:

- NPZ i metadata: obecność, schema 3/4, SHA256, indeks championów/ról, wymagane tablice/kształty oraz skończone wartości głównych tablic scoringu.
- `my_pool.json`: parsowanie/walidacja i aktywny wpis głównej roli.
- Lockfile/process discovery: jawne źródło i rozróżnienie pliku brakującego, niedostępnego/uprawnień oraz niepoprawnego; raport nie zawiera tokenu, command line ani surowych wyjątków.
- SSL: domyślny istniejący tryb HTTPS loopback bez weryfikacji CA jest oznaczony `WARN`, nie jako zweryfikowany certyfikat. Skonfigurowany CA musi dać się wczytać. W razie błędu CA/TLS nie ma automatycznego przejścia na `verify=False`.
- Najwyżej dwa GET do `https://127.0.0.1`: gameflow i — tylko w ChampSelect — aktualny draft. Bez proxy z otoczenia, przekierowań, retry loop i akcji kolejki/lobby. Przy domyślnym timeout 2 s każdy odczyt ma ograniczony czas.
- Exit 0 w zwykłym trybie oznacza poprawne pliki i połączenie w fazie None/Lobby/Matchmaking/ReadyCheck/ChampSelect. Podczas InProgress połączenie może działać, ale kolejny lobby nie jest jeszcze gotowy. Exit 1 oznacza konieczność sprawdzenia raportu. W trybie offline exit 0 potwierdza tylko pliki/konfigurację.

Nie jest to sprawdzenie serwerów Riot, uprawnień do konkretnej kolejki ani konfiguracji Vanguarda. Rzeczywisty test na Windowsie pozostaje do wykonania na PC.

## Dlaczego ten pick

Panel 2 pokazuje jedną krótką linię dla lidera puli/Auto-Fill Safe i skrócone uzasadnienie każdego Wildcarda w jego istniejącym wierszu. Przykład: `historia + · meta + · linia ?`.

Obliczenia dotyczą aktualnie wybranych postaci i przypisania MAP ról. W jednej małej paczce porównujemy kandydata z pustym własnym slotem, zachowując resztę draftu. Rzeczywiste wagi po kalibracji skalują składowe: meta, matchup tej samej roli, synergia, pozostała drużyna przeciwnika, kompozycja (AD/AP, CC, archetyp, SpikeTrap) i historia osobista. Dwie największe składowe co do wartości bezwzględnej, przekraczające 0,005 logitu, dają etykiety `+`/`−`. Jeśli nie ma przeciwnika na przypisanej roli, tekst zawiera `linia ?`.

Rozbicie liczbowe pozostaje w `pick.explanation.effects_logit`; suma zgadza się z warunkową zmianą logitu matematyki. Nie jest to Shapley, suma punktów procentowych, wyjaśnienie residual ML ani obietnica wyniku przeciw hipotetycznej przyszłej odpowiedzi. CVaR, komfort i inne preferencje utility pozostają oddzielne. Wygaszona przez kalibrację synergia nie dostaje wymyślonego bonusu. Opisy nie zmieniają prognoz, utility, kolejności ani kalibracji.

## Wyniki offline

- Pełny `uv run --locked pytest -q`: **209 passed**; połączenia sieciowe blokowane przez fixture testową.
- Testy LCU: Lobby bez ChampSelect, pełny draft, brak klienta, PermissionError, niepoprawne pliki/CA, 401/403/429/503, rozpoznanie przyczyny TLS, brak sekretów w raporcie i prawidłowe kody wyjścia.
- Regression limitu: trzy klastry z `max_matches=1` zapisują trzy nowe mecze; następny przebieg zapisuje kolejne trzy, nie licząc wcześniej zaakceptowanych.
- Uzasadnienia: dokładne ważone rozbicie dla Blue/Red, zerowy bonus wyłączonej synergii, brak wymyślonego rywala i identyczne P(win)/utility z opisami i bez nich.
- Lokalny `check-lcu --offline`: pliki poprawne, połączenie jawnie niezweryfikowane.
- Rzeczywisty `dashboard --replay swaps.json`: zakończony poprawnie. Układ 160×50 z rzeczywistymi artefaktami ma 41 linii przy dostępnej Xayah i 44 przy zbanowanej Xayah oraz pięciu Wildcardach; test kompaktowy 132×42 również przechodzi.
- Benchmark 50 iteracji na rolę: mediany **9,35–10,30 ms**, P95 **9,54–10,83 ms**, maksimum **11,81 ms**, zero cykli >50 ms. To pomiar bieżącego przebiegu, nie gwarancja czasu każdej klatki.

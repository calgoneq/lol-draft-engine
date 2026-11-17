# Faza 1: wykonanie i weryfikacja

Stan na 2026-11-15: implementacja offline gotowa; rzeczywisty klient Windows będzie dostępny użytkownikowi w środę 2026-11-18. Testy syntetyczne nie zastępują sprawdzenia na prawdziwym kliencie.

Zaimplementowano:

- Odczyt lockfile i argumentów procesu LeagueClient/LeagueClientUx na Windows/macOS; obsługa niestandardowej ścieżki.
- Dwa endpointy GET na literalnym HTTPS 127.0.0.1, izolowany SSL, brak proxy środowiskowych i przekierowań.
- Polling gameflow i champ select, brak wywołań champ select poza odpowiednią fazą, ponowne wykrywanie po restarcie i rotacji portu/tokena.
- Jawne stany disconnected/unavailable/error; brak starego draftu w widoku po błędzie lub wyjściu.
- Hover, wybór przed lockiem, lock, bany, puste role, Blue/Red lub nieznana strona, prośby swapów i historia pierwszych zaobserwowanych locków.
- Hash zmian semantycznych z pominięciem zegara i counter; offline replay oraz zapis anonimowych próbek.

## Teraz na Macu

```sh
uv sync --locked
uv run --locked pytest -q
uv run --locked python main.py replay tests/fixtures/lcu/soloq_blue.json
uv run --locked python main.py replay tests/fixtures/lcu/swaps.json
uv run --locked python main.py lcu --once
```

Ostatnie polecenie bez gry powinno wypisać `disconnected (client_not_found)` i zakończyć się bez błędu. Testy blokują sieć, symulują odpowiedzi HTTP i procesy Windows; nie wymagają klucza Riot ani klienta.

## Gdy będzie dostępny Windows

1. Przenieś repozytorium, wykonaj `uv sync --locked`. Nie przenoś macOS `.venv`; uv utworzy właściwe środowisko Windows. LCU nie wymaga Personal Key.
2. Uruchom klienta LoL. Jeśli instalacja jest niestandardowa, ustaw `LOL_PATH="D:/Riot Games/League of Legends"` w lokalnej `.env` albo zmień `windows_path`.
3. Wykonaj `uv run --locked python main.py lcu --once`. Oczekiwany jest stan gameflow (np. Lobby), nie client_not_found.
4. Przed wejściem do Custom Draft uruchom:

```sh
uv run --locked python main.py lcu --capture data/raw/lcu/custom-draft-01.jsonl
```

5. Sprawdź hover, kliknięcie bez zatwierdzania i lock. Jeśli to możliwe, zamień kolejność picków, potem championów w FINALIZATION. Polecenie obserwuje wyłącznie; wszystkie działania w kliencie wykonujesz samodzielnie.
6. Zatrzymaj Ctrl+C po opuszczeniu wyboru postaci. Odtwórz plik przez `main.py replay`. Zapisz 3–5 próbek obejmujących Custom Draft, zwykły SoloQ, obie strony mapy i dostępne scenariusze swapów. Nie trzeba dodge’ować meczów w celu zebrania próbek.
7. Sprawdź brak klienta/restart osobno poza aktywnym meczem. Watch powinien przejść na disconnected/unavailable i wrócić po ponownym uruchomieniu.
8. Porównaj w replay role, stronę, kolejność i wynik swapów z rzeczywistym przebiegiem. Dopiero po tym oznacz integrację jako zweryfikowaną i dodaj wybrane anonimowe próbki do fixture’ów.

## Znaczenie wyników

`my_side=None` oznacza brak wiarygodnych dowodów strony. Parser używa team 1/2 lub 100/200; kolejność pierwszego picka służy jako fallback tylko dla potwierdzonych kolejek 420/440 bez jednoczesnych picków. Custom Draft bez tych danych nie dostaje zgadywanej strony.

`pick_history` zachowuje oryginalny champion/aktor/order z pierwszego zaobserwowanego locka. Bieżące sloty korzystają z aktualnego składu po wymianie. Aktor oznacza cell ID w chwili akcji, nie trwałą tożsamość osoby. `history_complete=False` informuje, że proces dołączył po lockach albo utracił ciągłość; nie odtwarzamy niezaobserwowanych swapów.

Polling może pominąć krótkotrwałe stany pomiędzy próbkami. Jednoczesne akcje mają wspólną grupę kolejności. Dokładne timestampy akcji i pełne odtworzenie brakujących stanów nie są gwarantowane.

## Pliki i prywatność

Capture zapisuje tylko dozwolone pola draftu. Dane graczy i czatu nie trafiają do pliku; oryginalne game ID są zastępowane numerami lokalnymi. Nieznane przyszłe pola nie są kopiowane. Ścieżka `data/raw/` jest ignorowana przez Git. Nie dodawaj lockfile ani danych uwierzytelniających do repozytorium.

Endpointy LCU są nieoficjalne i mogą się zmieniać; [Riot opisuje ten zakres wsparcia](https://developer.riotgames.com/docs/lol#league-client-api). Rozbieżności rzeczywistego Windows payloadu powinny zostać utrwalone w anonimowym regression fixture, zanim zmieni się parser.

## Dodatkowy check przed Fazą 2 (2026-11-15)

- Testy symulują `psutil.AccessDenied`, `psutil.NoSuchProcess` i `PermissionError` podczas odczytu procesu/lockfile. Niedostępny proces nie blokuje następnego procesu ani fallbacku do lockfile; `OSError` obejmuje chwilowy Windows sharing violation.
- Sprawdzono `uv sync --locked --dry-run --python-platform x86_64-pc-windows-msvc --python 3.12 --no-build`: rozwiązanie zgodne z lockfile, dostępne paczki binarne dla Windows x64. Ten check nie uruchamia DLL na Windows; rzeczywisty `uv sync` i importy pozostają do sprawdzenia na PC.
- `observed locks` w CLI to długość `DraftState.pick_history`. Regression test zachowuje championa 103 i pierwotnego aktora/grupę kolejności sprzed odpowiedzi wroga także wtedy, gdy FINALIZATION przeniesie championa do innego slotu i zmieni `actions`. Dla późniejszego Marginal Shift/Pick Regret używać historii, nie aktualnego właściciela championa. Jednoczesne akcje i stany pominięte między pollami nadal nie dają dokładnego czasu locka; nie oznaczać ich automatycznie jako rozstrzygnięty blind/counter.

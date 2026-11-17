# Pierwsze uruchomienie na Windows

1. Zaloguj się na GitHubie jako `calgoneq`. Otwórz [prywatne repozytorium](https://github.com/calgoneq/lol-draft-engine), kliknij **Code → Download ZIP** i rozpakuj. Jeśli masz Git, możesz też użyć `git clone https://github.com/calgoneq/lol-draft-engine.git`.
2. Otwórz PowerShell w folderze z `main.py`. Jeśli `uv --version` nie działa, zainstaluj [uv](https://docs.astral.sh/uv/getting-started/installation/) i otwórz PowerShell ponownie.

   ```powershell
   winget install --id astral-sh.uv -e
   ```

3. Zainstaluj zależności i odtwórz draft z Xayah. `uv` utworzy lokalne środowisko z Pythonem 3.12. Macierze 40k są już w repozytorium.

   ```powershell
   uv sync --locked
   uv run --locked python main.py dashboard --artifact-dir data/artifacts/16.22-40000 --replay tests/fixtures/lcu/xayah_first_pick.json --interval 2
   ```

4. Uruchom League of Legends i zaloguj się. Sprawdź połączenie, a po komunikacie `GOTOWE` uruchom dashboard. Zostaw terminal włączony przez kolejne lobby. `Ctrl+C` zatrzymuje aplikację.

   ```powershell
   uv run --locked python main.py check-lcu --artifact-dir data/artifacts/16.22-40000
   uv run --locked python main.py dashboard --artifact-dir data/artifacts/16.22-40000
   ```

5. Zagraj po kolei:

   - **Boty** — sprawdź, czy terminal zauważa wejście do wyboru postaci i przejście do gry. W tym trybie role lub picki przeciwnika mogą być niedostępne.
   - **Normalny draft** — sprawdź swoją rolę, panel banów w trakcie banowania, aktualizacje przy lockach i widok po ostatnim picku.
   - **SoloQ** — sprawdź te same elementy w rankingu. `P(win)` na artefakcie 40k pokazuje `NIEKALIBROWANE`. ML Check i alert Dodge są wyłączone.

Jeśli `check-lcu` nie znajduje klienta po zalogowaniu, ustaw w tym samym PowerShellu ścieżkę do rzeczywistego folderu instalacji i ponów test. Przykład dla instalacji na dysku `D:`:

```powershell
$env:LOL_PATH = 'D:\Riot Games\League of Legends'
uv run --locked python main.py check-lcu --artifact-dir data/artifacts/16.22-40000
```

Dashboard lokalny działa bez klucza Riot. Jeśli chcesz zachować personalizację z Maca, przenieś osobno `data/raw/private/my_games.parquet` do tej samej ścieżki pod folderem projektu na Windows.

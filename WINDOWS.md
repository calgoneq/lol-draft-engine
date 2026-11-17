# Pierwsze uruchomienie na Windows

1. Zaloguj się na GitHubie jako `calgoneq`. Otwórz [prywatne repozytorium](https://github.com/calgoneq/lol-draft-engine), kliknij **Code → Download ZIP** i rozpakuj. Jeśli masz Git, możesz też użyć `git clone https://github.com/calgoneq/lol-draft-engine.git`.
2. Otwórz PowerShell w folderze z `main.py`. Jeśli `uv --version` nie działa, zainstaluj [uv](https://docs.astral.sh/uv/getting-started/installation/) i otwórz PowerShell ponownie.

   ```powershell
   winget install --id astral-sh.uv -e
   ```

3. Zainstaluj zależności, sprawdź historię i odtwórz draft z Xayah. `uv` utworzy lokalne środowisko z Pythonem 3.12. Macierze 40k i oba prywatne pliki są już w repozytorium:

   - `data/raw/private/my_games.parquet` — wyniki do osobistego modelu Bayesa;
   - `data/raw/private/my_timeline_features.parquet` — Twoje pomiary GD@15.

   ```powershell
   uv sync --locked
   uv run --locked python main.py engine-check --artifact-dir data/artifacts/16.22-40000
   uv run --locked python main.py dashboard --artifact-dir data/artifacts/16.22-40000 --replay tests/fixtures/lcu/xayah_first_pick.json --interval 2
   ```

   W `engine-check` sprawdź `games_used` oraz `personal_gd15_n` przy Xayah (`champion_id: 498`). Po jej wyborze dashboard pokaże obok siebie `Ty … (n=…)` i `Meta … (n=…)`. Pliki zawierają 198 gier, ale bieżące okno 90 dni i dostępność ramki @15 mogą zmniejszać liczniki. Brak pomiarów daje `—`, a nie zero złota.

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

Dashboard lokalny działa bez klucza Riot. Przy świeżym klonie / ZIP oba prywatne pliki są już na miejscu. Jeśli pobrałeś starszą wersję repozytorium przez Git, przed grą wykonaj `git pull --ff-only`; przy ZIP pobierz nową paczkę.

Jeśli później odświeżysz historię na Macu, skopiuj **oba pliki z tego samego pobrania** do `data/raw/private/` na Windows (nadpisując starsze), a następnie uruchom dashboard ponownie. Nie trzeba kopiować całego cache meczów ani przebudowywać macierzy.

Program nie pobiera nowych gier automatycznie po meczu. Historię możesz odświeżyć na PC po dodaniu swojego klucza do lokalnego `.env` (na bazie `.env.example`):

```powershell
uv run --locked python main.py history
```

Po zakończeniu pobierania zrestartuj dashboard. `.env` nie jest częścią repozytorium. Wynik analizy profilu linii i frontu opisuje [raport diagnostyczny](docs/personal-lane-diagnostics.md); nie zmienia on wag ani `p_win`.

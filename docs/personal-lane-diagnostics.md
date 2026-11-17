# Osobiste GD@15 i diagnostyka profilu linii — 2026-11-17

Dashboard pokazuje teraz osobiste GD@15 obok wartości z mety. Eksperyment na historii gracza **nie daje wystarczających podstaw do dodania profilu linii ani premii za front do utility**. `p_win`, dotychczasowy Bayes, ranking, kalibracja i ML pozostają bez zmian.

## Co oznaczają liczby w dashboardzie

- **Ty:** średnia arytmetyczna różnicy złota względem przeciwnika na tej samej roli, osobno dla `(champion_id, role)`, z ostatnich `collector.max_history_days` dni (domyślnie 90). Bez dodatkowego time decay. Istniejący półokres 45 dni nadal dotyczy modelu Bayesa opartego na wynikach.
- **Meta:** dotychczasowe, wygładzone GD@15 z najstarszego bloku treningowego macierzy. Nie jest to dopasowana do Twojej rangi grupa kontrolna ani prognoza Twojego indywidualnego wyniku.
- **n:** liczba poprawnych obserwacji @15, nie liczba wszystkich gier i nie masa prioru. Brak danych daje `— (0)`, nie `0g`.

Łączenie prywatnych plików używa `(match_id, puuid)` i sprawdza identyfikator uczestnika. Identyczne duplikaty liczone są raz; sprzeczne rekordy są pomijane. Wymagane są: SoloQ 420, mapa 11, wiarygodna rola, ukończony mecz trwający co najmniej 900 sekund, zidentyfikowany przeciwnik i dostępna ramka @15 z poprawnym offsetem, w tolerancji 5 sekund. Wartości niefinitywne i pomiary po końcu gry odpadają. Nie podstawiamy statystyk końcowych za brakującą ramkę.

Weryfikacja 17 listopada 2026, około 14:37 UTC, na artefakcie `16.22-40000`:

| Xayah BOTTOM | GD@15 | n |
|---|---:|---:|
| Twoje bieżące okno 90 dni | +158g | 137 |
| Meta: blok treningowy | −54g | 307 |

Pełny zapisany eksport zawiera 198 gier, w tym 196 poprawnych pomiarów @15. Archiwalne podsumowanie Xayah to +142g przy n=139 (81/139 gier z przewagą @15). Różnica wobec dashboardu wynika z przesuwającego się okna 90 dni: jego stan ustalamy przy uruchomieniu aplikacji. Nie sugeruje zmiany wyników zapisanych meczów.

## Chronologiczny eksperyment diagnostyczny

Protokół i hashe wejściowych Parquetów zapisano przed oceną późniejszego bloku w `data/artifacts/personal-diagnostics/protocol.json`. To eksploracja wcześniej dostępnej historii prywatnej, **nie nowy ślepy test produkcyjny** i nie ponowne otwieranie testu Fazy 5.

Analiza obejmuje 196 pomiarów z 19 sierpnia–12 listopada 2026. Jej 90-dniowe okno kończy się przy ostatnim zapisanym meczu, aby ocenić cały eksport. Starsze 117 gier służy do dopasowania, późniejsze 79 do oceny. Granica to `2026-09-28T22:33:30.117Z`; żaden treningowy mecz nie kończy się po tej granicy (0 usuniętych nakładających się meczów).

Każdy profil przed meczem powstaje wyłącznie z **wcześniej zakończonych** gier tej samej postaci i roli, z okna 90 dni. Używamy średniego GD@15 i częstości dodatniego GD@15; neutralny prior o masie 20 ogranicza skrajności przy małej próbce. Podczas późniejszego bloku profil może być aktualizowany po ukończeniu wcześniejszych gier tego bloku, ale współczynniki regresji pozostają zamrożone. Dwa mecze testowe nie mają wcześniejszych obserwacji championa/roli i dostają neutralny profil.

Porównujemy trzy małe modele diagnostyczne: identyfikatory championa/roli znane w treningu; te same cechy plus historyczny profil; oraz profil plus obecność frontu i interakcja z historyczną częstością braku przewagi. Dla wszystkich ustalono `LogisticRegression(C=0.25, l1_ratio=0)` bez dostrajania po wynikach testu. Nie zastępują one silnika matematycznego.

„Front” jest przybliżeniem dostępnym w drafcie: co najmniej jeden champion z zapisanej, konserwatywnej listy tanków/osłony wśród pozostałych czterech sojuszników. Składy odczytano z lokalnego cache oficjalnych odpowiedzi MATCH-V5; dostępne były dla wszystkich 196 meczów. Nie używamy pomeczowego przyjętego damage, buildów ani obecnego GD@15 jako cechy predykcyjnej. Lista i definicja są w protokole, a surowy cache nie jest potrzebny do działania dashboardu.

## Wyniki na późniejszych 79 grach

Niższe Logloss/Brier są lepsze. ECE na tak małej próbie pozostaje orientacyjne.

| Model diagnostyczny | Logloss | Brier | ECE |
|---|---:|---:|---:|
| Stały prior WR ze starszego bloku | 0.693135 | 0.249983 | 0.031380 |
| Champion/rola | 0.688433 | 0.247663 | 0.033575 |
| + historyczny profil linii | 0.688091 | 0.247493 | 0.033425 |
| + front i interakcja z profilem | 0.690348 | 0.248584 | 0.031929 |

Parowane przedziały 95% z 2000 replik bootstrapu całych dni UTC (20 dni testowych, około 11.8 efektywnych klastrów):

- Profil vs champion/rola: ΔLogloss **−0.000341**, przedział **[−0.000932; +0.000152]**; ΔBrier −0.000170, przedział [−0.000465; +0.000077]. Minimalna poprawa nie ma przekonującego wsparcia.
- Front vs profil: ΔLogloss **+0.002257**, przedział **[−0.002046; +0.006918]**; ΔBrier +0.001091, przedział [−0.001036; +0.003399]. Punktowo wynik się pogarsza, niepewność obejmuje obie strony.

Przedziały warunkują na raz dopasowanych modelach; nie obejmują niepewności treningu. Bootstrap dni ogranicza zależność wewnątrz sesji, ale nie usuwa wszystkich zależności, zmian patcha ani poziomu gry. Przy jednym użytkowniku bootstrap po graczu nie tworzyłby niezależnych próbek. Nie można traktować 196 meczów jak 196 niezależnych eksperymentów.

## Retrospekcja: przewaga/strata @15 i front

Poniżej używamy rzeczywistego GD@15 danego meczu **wyłącznie opisowo**, już po jego rozegraniu.

| Późniejszy blok | Wygrane / n | WR |
|---|---:|---:|
| Wszystkie postacie: przewaga @15 | 21 / 33 | 63.6% |
| Wszystkie postacie: strata @15 | 21 / 46 | 45.7% |
| Strata @15, z frontem | 9 / 18 | 50.0% |
| Strata @15, bez frontu | 12 / 28 | 42.9% |
| Xayah BOTTOM: strata @15, z frontem | 5 / 10 | 50.0% |
| Xayah BOTTOM: strata @15, bez frontu | 7 / 14 | 50.0% |

Ogólna różnica +7.1 pp dla frontu przy stracie ma bardzo szeroki przedział **[−25.3; +34.0 pp]**. Podzbiór obejmuje tylko 18 dni i nie spełnia minimalnej liczby klastrów użytej w diagnostyce. Na samej Xayah obie małe grupy mają identyczny WR.

To nie dowód, że front powoduje lepszy wynik przy stracie. Zespoły różnią się siłą, matchupami i stylem, a sam front może wpływać na to, czy gracz w ogóle trafi do grupy „strata @15”. Własne GD@15 jest też wynikiem współpracy supporta/junglera, a nie czystą miarą umiejętności gracza.

Decyzja: **pokazywać pomiary i n, nie dodawać nowej wagi do utility**. Ewentualną zmianę można ocenić na nowych, przyszłych meczach według wcześniej ustalonego protokołu. Nie dostrajaliśmy listy frontu ani regularyzacji do obecnych wyników.

## Odtworzenie i przenoszenie na Windows

Gotowy raport maszynowy: `data/artifacts/personal-diagnostics/report.json`. Powtórzenie diagnostyki na Macu, bez sieci, wymaga obu prywatnych plików oraz lokalnego cache składów:

```sh
uv run --locked python -m src.ml.personal_diagnostics
```

Na Windows wystarczą macierze i **oba Parquety dołączone do prywatnego repozytorium**; szczegóły są w [WINDOWS.md](../WINDOWS.md). Dashboard i `engine-check` nie potrzebują surowego cache ani klucza Riot. Dane są wczytywane przy starcie. Kolejne gry trzeba pobrać poleceniem `history` i zrestartować aplikację.

Weryfikacja lokalna: 232 testy offline; sprawdzone łączenie plików, braki/duplikaty, okno czasu, brak wycieku z późniejszych meczów, wyłączenie danych prywatnych dla ewaluacji globalnej i niezmienność `p_win`, utility oraz Shapleya. Ten sam pełny zestaw przeszedł w paczce przeznaczonej do klonowania na Windows, bez surowego cache. Replay Xayah sprawdzony w 160×50 i 132×42, a komenda `dashboard --replay` dochodzi do FINALIZATION z oboma GD@15.

Benchmark tej paczki na Macu: po 100 cykli dla pięciu ról; mediany 10.4–11.6 ms, maksimum 16.0 ms, zero cykli >50 ms. To pomiar lokalny, nie test wydajności na docelowym Windowsie. `check-lcu --offline` potwierdza gotowość plików; połączenie z prawdziwym klientem pozostaje do sprawdzenia na PC.

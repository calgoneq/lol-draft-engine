# Faza 3 — silnik NumPy i weryfikacja, 2026-11-16

Ten raport opisuje przekazanie Fazy 3. Późniejsze poprawki kar w małych koalicjach, prioru prywatnego matchupu, wygładzania, Wildcard oraz aktualne testy i dashboard opisuje [raport Fazy 4](phase4-verification.md).

## Stan i dane

Nocna kolekcja zakończyła się sukcesem: 12 000 kompletnych meczów (120 000 uczestników) patcha 16.22, 2500 timeline’ów (25 000 rekordów uczestników), 17 617 żądań API, 9 h 8 min. Kohorta 1200 kont obejmuje 947 Master, 43 Grandmaster, 22 Challenger i 188 Diamond I według rangi przy pobraniu. Nie jest to dowód historycznej rangi każdego uczestnika.

Artefakt został przebudowany. Bloki: 7188 meczów budujących macierze, 2377 do uczenia wag, 1176 do kalibracji, 1200 do końcowego testu. 59 meczów przecinających granice bloków zostało pominiętych. Silnik używa macierzy najstarszego bloku, a nie wyników holdoutu.

Prywatny Bayes wykorzystuje **198 gier ze wszystkich siedmiu patchy 16.16–16.22**, nie tylko dziewięć z aktualnego patcha. Wiek liczy ponownie względem as-of bootstrapu; okno 90 dni i half-life 45 dni. Aktualna suma wag W wynosi około 91, a Kish n_eff około 174,85. W i n_eff mają różne znaczenie. Włączenie resetu championa albo jawnej wagi zgodności patcha może ograniczyć próbkę; zwykła zmiana patcha jej nie zeruje. Mecze przyszłe i niezakończone w chwili as-of nie wchodzą do statystyk.

## Uruchamianie

```sh
uv run --locked python main.py history-report
uv run --locked python main.py engine-check
uv run --locked python main.py engine-replay tests/fixtures/lcu/swaps.json --role BOTTOM
uv run --locked python main.py engine-replay tests/fixtures/lcu/swaps.json --role MIDDLE
uv run --locked python main.py benchmark --iterations 50
uv run --locked pytest -q
```

`--role` to jawny override wyłącznie do replayu; nie dowodzi roli z rzeczywistego Custom Drafta. Te polecenia nie wymagają klienta gry ani nowych wywołań Riot API. Diagnostyka nie jest jeszcze pełnym TUI z Fazy 4.

Raport historyczny jest również w ignorowanym przez Git `data/raw/private/history-report.md`. Podsumowanie 198 gier: 54,5% WR, 117,3 CS@15 i −9 GD@15; 196 obserwacji @15. WR jest nieważonym wynikiem gier, a nie posteriorowym wynikiem modelu. Role: BOTTOM 164, MIDDLE 13, TOP 10, UTILITY 6, JUNGLE 5.

## Pula i Recency Gate

`config/my_pool.json`: primary_role BOTTOM; stała pula dokładnie Xayah (498), Jinx (222), Kai’Sa (145), wszystkie pinned. Komfort startowy 1,00 / 0,80 / 0,60 jest edytowalną preferencją, nie prawdopodobieństwem zwycięstwa. Wszystkie role są allowed, a off_role_mode to safe_meta. W konfiguracji osobistej nie ma wymuszonego Veigara ani Malphite’a.

`recency_min_games=5`, `recency_window_days=90`, `recency_pinned_comfort_factor=0.8`. Aktywność jest liczona per champion/rola, na unikalnych, zakończonych meczach. Obecne liczby: Xayah 141, Jinx 15, Kai’Sa 6 — wszystkie przechodzą gate.

- Zwykły wpis poniżej progu wypada z aktywnych rekomendacji; JSON nie jest usuwany.
- Pinned działa tylko na primary_role. Poniżej progu wpis zostaje z etykietą „mało grane ostatnio” i komfortem pomnożonym przez 0,8. Ręczne enabled=false i bany nadal go wykluczają.
- Na off-role nie dopisujemy automatycznie sztywnej osobistej puli. Przekroczenie progu daje oznaczenie recently_practiced; Meta Safe nadal wymaga przejścia filtrów bezpieczeństwa. Brak własnej praktyki nie blokuje całego fallbacku — jego celem jest właśnie pomoc na off-role.
- Gate nie modyfikuje logitu, P(Win), tau ani wag Bayesa. Obniżony komfort zastępuje dotychczasowy komfort w jednym składniku utility; nie jest kolejną dodaną karą za wiek. Time decay osłabia dowody i prowadzi do prioru, nie stanowi sam w sobie kary za brak praktyki.

Bootstrap wyznacza statystyki as-of i trzyma je w pamięci. Po dopisaniu historii/zmianie konfiguracji uruchom silnik ponownie; integracja odświeżania z pętlą TUI należy do Fazy 4.

## Auto-Fill Safe

TOP/MIDDLE/JUNGLE/UTILITY korzystają z dynamicznych rekomendacji pod aktualny draft. Wybór jest ograniczony przez `config/offrole_safety.json`: konserwatywną, ręcznie ocenioną listę prostych zestawów umiejętności per rola. To filtr dopuszczalności z mety, nie osobista pula. Lista jest edytowalna; nie dowodzi empirycznie niskiego skill floor i nie usuwa trudności makro danej roli.

Sama ogólna difficulty z Data Dragon okazała się niewystarczająca: przepuszczała Camille/Zoe. Oficjalne metadane zachowano jako informację pomocniczą, lecz runtime opiera filtr mechaniczny na lokalnym przeglądzie. Nieznana postać/rola nie przechodzi filtra domyślnie.

Domyślne warunki: co najmniej 50 obserwacji champion/rola w najstarszym bloku oraz 10 obserwacji z kont wybranych w kohorcie Master/GM/Challenger. Wysoki OTP skew > 8 pp wyklucza championa, jeśli obie grupy mają po co najmniej 10 obserwacji. Bez takiego wsparcia OTP ma status insufficient; nie nazywamy zera dowodem łatwości. Mechaniczny filtr nadal obowiązuje. Komfort, trudność i OTP nie dodają ręcznych bonusów do p_win.

Po tych filtrach i usunięciu picków/banów pokazywane jest Top 5 według utility pod konkretny draft; przy niewystarczającej bazie lista jest krótsza z wyjaśnieniem. Obecna baza ma przed wykluczeniami draftu 7 kandydatów TOP, 7 JUNGLE, 7 MIDDLE i 11 UTILITY. CVaR pozostaje ograniczony do osobistej puli; nie obliczamy kosztownej macierzy CVaR dla wszystkich kandydatów off-role.

## Model i interpretacja

- `flex_solver.py`: wspólne przypisania pięciu unikalnych ról, maksymalnie 120 permutacji; posterior, marginały i MAP. Nie czyta enemy spell1Id/assignedPosition. Opcjonalne locked_enemy_roles indeksowane są cell ID. Sprzeczne override’y kończą się jawnym błędem. Brak wsparcia priorów daje oznaczony fallback.
- `math_model.py`: log-odds, cechy per champion/rola, ważone interakcje przeciwników i sojuszników, nieliniowe kary AD/AP przeciw frontline, CC i archetypy oraz implementacja SpikeTrap. Siła globalna pochodzi z zamrożonego posterioru Fazy 2; funkcja hierarchical_strength obsługuje jawne priory Diamond/poprzedniego patcha i gamma. Nie fabrykujemy osobnych historycznych tierów ani nieistniejącego artefaktu poprzedniego patcha.
- Prywatny poziom champion/rola to posterior Beta ze środkiem w priorze globalnym i masą tau_champion=50. Matchup ma mocniejszy prior tau_matchup=80 skupiony wokół globalnego matchupu i prywatnego efektu championa; residual nie dodaje efektu championa drugi raz. To nadal odniesienie do champion/rola, nie skorygowany o wszystkie dawne drafty model przyczynowy.
- `simulator.py`: Top 3 kontrfaktyczne odpowiedzi dla 10 slotów (Top 5 dla lokalnego Safe fallbacku), CVaR dolnego ogona 15% wygranych / górnego ogona strat z ułamkową masą granicznego atomu. Rozkład odpowiedzi oparty jest na demand i softmax kontrmatchupu. Risk to CVaR straty; wpływa na utility, nie P(Win).
- Bany mają relatywną skalę 0–10, uwzględniają bieżące locki i nieliniowe dopasowanie, a także demand PR/(1−BR). Chronią hovery sojuszników, wybrane/zbanowane postacie i osobistą pulę. BR pochodzi z surowych meczów wyłącznie najstarszego bloku. Wyniki pomocnicze są cache’owane według hasha artefaktu.
- Marginal Shift i Pick Regret są zapisywane przy zaobserwowanym locku względem poprzedniego kontekstu decyzji. FINALIZATION nie przepisuje tych wyników. Kilka locków pomiędzy pollami daje wspólny shift, bez wymyślania indywidualnych czasów/regretów; nieznana rola, brak wcześniejszego stanu albo pick poza pulą daje jawne null z powodem.

Scoring wykorzystuje wspólne przypisanie MAP z solvera; marginały pokazują niepewność ról. Nie twierdzimy, że nieliniowy score jest pełną średnią po wszystkich hipotetycznych draftach. Otwarte sloty są nieobsadzonymi slotami modelu; predykcje kandydatów porównują jawne scenariusze. Wynik P(Win) w Fazie 3 jest **niekalibrowany**. expected_gd15 jest osobną prognozą champion/rola, a recommendation_utility nie jest procentem wygranej.

SpikeTrap oparty na warunkowych krzywych długości jest zaimplementowany, ale ma domyślną wagę 0; te krzywe nie dowodzą przyczynowej siły faz gry. Preferencja early i dodatkowa kara OTP w utility też są domyślnie wyłączone. Kalibracja i ablacje należą do Fazy 5.

Próg Dodge 0,38 jest wyliczany jako below_dodge_threshold. Automatyczny sygnał dodge_warning wymaga calibrated=true; obecny loader ustawia false. Informacja o koszcie Apex −20 LP i wpływie na MMR pochodzi z [Riot Support](https://support.riotgames.com/en-us/league-of-legends/gameplay/queue-dodging/). Silnik niczego nie klika ani nie wykonuje dodge’a.

## Shapley: doprecyzowanie matematyczne

32 koalicje dają dokładny Shapley pięciu graczy **przy ustalonym przeciwniku**. Dla nieliniowych interakcji między 10 graczami jest to inna gra niż pełne przypisanie wpływu 10 osób. Dlatego są dwa API: team_attribution (32, baseline zawiera stałego przeciwnika) i attribution (1024, pełne 10 osób). Główny raport używa 1024; suma udziałów + jawny baseline strony równa się całemu logitowi. Nie przypisujemy biasu mapy arbitralnie jednemu graczowi. Testy obejmują interakcję trójstronną, dummy player, symetrię i dokładność sumowania.

## Testy i integracja

`uv run --locked pytest -q`: **146 passed** (1,92 s). Testy obejmują pełne fazy 0–3, obsługę błędów procesu/lockfile, chronologię prywatnej historii, gate aktywności, ograniczenia puli, CVaR, przypisania ról, wspólny kontekst picków i banów, dokładność Shapleya oraz zachowanie Pick Regret po swapach.

`connector.py` przechwytuje `psutil.AccessDenied` i `psutil.NoSuchProcess` przez klasę bazową `psutil.Error`; `PermissionError` przez `OSError`. Oba przypadki są sprawdzane w testach. Dry-run synchronizacji uv dla Windows x86_64 przeszedł w Fazie 1. Faktyczny start bibliotek i sesja LCU na Windows/Vanguard pozostają do sprawdzenia na PC; macOS bez klienta tego nie potwierdza.

## Benchmark

50 iteracji na scenariusz po rozgrzewce, pełne analyze na 173 championach: flex, 10 slotów, CVaR osobistej puli, bany i pełny Shapley 1024. I/O/bootstrap poza pomiarem; live moduły nie importują Polarsa ani nie czytają plików. Wynik na tym Macu:

| Rola lokalna | Mediana ms | P95 ms | Max ms |
|---|---:|---:|---:|
| BOTTOM | 14,364 | 14,738 | 14,936 |
| TOP | 11,293 | 11,606 | 11,978 |
| MIDDLE | 11,254 | 11,609 | 11,726 |
| JUNGLE | 11,672 | 11,811 | 11,953 |
| UTILITY | 11,511 | 11,662 | 11,788 |

Budżet 40–50 ms spełniony w tym pomiarze. To wynik sprzętu i scenariuszy testowych, nie gwarancja każdego komputera. Bootstrap po nowym artefakcie dodatkowo czyta raw cache dla ban rates; kolejne uruchomienia korzystają z runtime_support.json.

# Ocena rozszerzeń v2 — 2026-11-15

Podstawa: `technika_v2.txt` (główna specyfikacja), dokumentacja Riot oraz odczyt jednego rzeczywistego meczu i jego timeline. Ustalenia zostały zaakceptowane i włączone do głównej specyfikacji 2026-11-15. Nie oznacza to implementacji Fazy 2–5 ani obsługi proponowanych ustawień przez obecny loader.

Personal Key działa: LEAGUE-V4 i MATCH-V5 zwróciły HTTP 200. Limit aplikacji w nagłówkach: 20/s i 100/120 s. Wyższe limity metod nie znoszą limitu aplikacji.

| Punkt | Dopisać do v2 teraz | Odłożyć |
| --- | --- | --- |
| 1 | Timeline wszystkich kwalifikujących się prywatnych meczów, osobny cache i tabela cech @10/@15 | Pełne odtwarzanie ekwipunku i scoring indywidualnych item spików |
| 2 | Twarde okno historii, zanik czasu, zakres patchy, liczniki jakości próbki | Odtwarzanie nieznanej historycznej rangi, strojenie osobnych parametrów dla każdej pary |
| 3 | Główna rola, jawna pula per rola, komfort per champion/rola | Osobne modele main/off-role i automatyczne wykrywanie autofilla z samego MATCH-V5 |
| 4 | Oddzielne przewidywane P(Win), GD@15 i wynik preferencji | Ręczne dodawanie bonusu early-game do skalibrowanego prawdopodobieństwa |
| 5 | Dane potrzebne do późniejszych analiz i prosty licznik sesji | Model zmęczenia/tiltu i wpływ statusu sesji na rekomendacje |

## 1. Timeline prywatnej historii

Rekomendacja: pobierać już w Fazie 2, ale rozdzielić pozyskiwanie danych od zaawansowanej rekonstrukcji przedmiotów. Dla N kwalifikujących się, niecache'owanych gier dochodzi N żądań timeline. Przy 100 żądaniach/120 s 500 dodatkowych timeline'ów to budżet około 10 minut przy płynnym wykorzystaniu limitu; szczegóły 500 meczów plus timeline to około 20 minut, bez kosztu listowania, retry i współdzielonego ruchu. Nie jest to gwarantowany czas ścienny: krótkie bursty, okna limitów i opóźnienia zmieniają wynik. Pobieranie działa offline, przyrostowo, ze wspólnym limitem dla wszystkich zadań na tym samym hoście.

Schemat:

- `my_games.parquet`: jeden wiersz na `(match_id, puuid)`, rola, champion, patch, czasy UTC, wynik, statystyki meczu.
- `my_timeline_features.parquet`: ten sam klucz; CS@10/@15, GD@15, XPD@15, faktyczny timestamp snapshotu, identyfikator porównywanego uczestnika, wersja ekstraktora i flagi jakości.
- Surowy timeline jako skompresowany cache per match ID, wspólny dla prywatnego i globalnego kolektora.
- Osobny status pobrania szczegółów i timeline w kolejce. Sukces szczegółów nie oznacza sukcesu timeline. 429/5xx oznaczają retry, a brak timeline nie usuwa poprawnych szczegółów meczu.
- Zdarzenia przedmiotów można później wyeksportować do osobnej tabeli `(match_id, participant_id, frame_index, event_index)`; timestamp sam nie gwarantuje unikalności ani kolejności zdarzeń.

CS definiować jako `minionsKilled + jungleMinionsKilled`. GD jako różnicę `totalGold`, nie `currentGold`; XPD z `xp`. Dla porównania 1v1 przypisać przeciwnika z przeciwnej drużyny na tej samej `teamPosition`, z flagą niepewności roli; nie utożsamiać tego automatycznie z faktycznym przeciwnikiem na linii po swapach. Obie strony liczyć z tego samego frame. Osobno nazwać ewentualny team GD@15.

Snapshoty są nominalnie minutowe, lecz w sprawdzonym meczu `frameInterval=60000`, a obserwacja koło 15:00 miała `timestamp=900367`. Dobierać snapshot po timestampie z jawną tolerancją (np. ±5 s), zapisać rzeczywisty czas i odchylenie. Brak odpowiedniego snapshotu lub zakończenie meczu przed 15. minutą daje null, a nie 0. Analizy @15 warunkują się na meczach, które dotrwały do tego momentu. Pola `challenges` nie zastępują jednolitego pomiaru timeline.

Timestamp kupna nie jest jeszcze wiarygodnym czasem ukończenia aktywnego item spiku. Trzeba uwzględnić undo zakupu/sprzedaży, zużycie komponentów (`ITEM_DESTROYED`), transformacje, przedmioty przyznawane systemowo i metadane właściwego patcha. W sprawdzonym meczu wystąpił `ITEM_UNDO` z `beforeId=0` i `afterId=0`; odpowiada to zgłoszeniu w repozytorium Riot. Niejednoznaczny przypadek oznaczać flagą, bez zgadywania do scoringu. Przechować dane teraz, pełną rekonstrukcję i jej wpływ na rekomendacje odłożyć.

Źródła: [MATCH-V5](https://developer.riotgames.com/apis#match-v5), [limity Riot](https://developer.riotgames.com/docs/portal#web-apis_rate-limiting), [zgłoszenie ITEM_UNDO](https://github.com/RiotGames/developer-relations/issues/1174). Zgłoszenie pochodzi od użytkownika; jego przypadek został niezależnie odtworzony przez API podczas tego przeglądu.

## 2. Horyzont historii i historyczna ranga

MATCH-V5 nie udostępnia historycznego tier/division/MMR. Obecna ranga z LEAGUE-V4 nie jest dowodem rangi w momencie starego meczu. Ten sam problem dotyczy globalnych danych: mecze dzisiejszych graczy Master+ nie musiały być meczami Master+ w chwili rozegrania. W metadanych nazwać to kohortą wybraną według rangi w momencie pobrania.

Jawne reguły kwalifikacji dopisać teraz: queue 420, właściwa mapa, odrzucenie niepełnych/remake danych, `max_history_days`, `max_matches`, opcjonalna data ręcznego resetu i polityka zgodności patchy. Filtr `startTime` w matchlist jest w sekundach Unix; `gameStartTimestamp` w szczegółach w milisekundach. Ponownie walidować zakres lokalnie. Nie kasować starszego cache przy skróceniu okna.

Rozdzielić reguły globalnej macierzy aktualnego patcha od prywatnej historii: prywatne gry można zachować z wielu patchy, ale z jawną identyfikacją wersji, kontrolą zgodności i ważeniem. Zasada zakazująca mieszania patchy nie powinna usuwać całej prywatnej próbki w dniu aktualizacji gry.

Pragmatyczny punkt startowy do walidacji: 90 dni, maksymalnie 500 najnowszych meczów, istniejący half-life 45 dni. 30 dni jest kandydatem do porównania, nie automatycznym ulepszeniem. Nie skracać jednocześnie okna i półokresu bez sprawdzenia utraty próbki. Wiek 45 dni ma wagę 0.5, 90 dni 0.25. Rework czy istotna zmiana systemu wymaga resetu albo obniżenia wiarygodności historycznych danych; nie należy dowolnie rozszerzać funkcji porównującej sąsiednie patche na wielomiesięczną historię.

Minimalna hierarchia personalizacji: globalny model dla roli/matchupu → prywatny efekt `(champion, role)` → silniej wygładzana korekta `(champion, role, enemy champion)`. Przy małej próbce wracać do wyższego poziomu, zamiast pobierać coraz starsze gry lub ukrywać niepewność. W miarę rozwoju modelu offset odnosić do oczekiwania modelu bazowego dla tych gier, aby surowy prywatny WR nie wchłaniał łatwiejszych draftów/patchy.

Przechowywać osobno liczbę gier, sumę wag `W=sum(w)` i diagnostykę `n_eff=(sum(w))^2/sum(w^2)`. Kish n_eff nie jest sumą ważonych gier: sama równa starość całej próbki go nie zmniejsza, więc nie może zastąpić zaniku siły dowodu W w shrinkage. `tau_matchup` stroić globalnie/na poziomie roli, nie dla każdej skąpej pary; wyniki oceniać chronologicznie. W tej fazie nie ma danych uzasadniających konkretną optymalną wartość tau.

Opcjonalnie zapisywać od teraz `rank_observed_at`, tier, division i LP jako obserwację pobrania. Nie udawać, że odtwarza to dokładną rangę dowolnego historycznego meczu.

## 3. Main role, off-role i autofill

Dopisać `primary_role` i jawną listę dopuszczonych championów per rola. Obecne wpisy mają już `(champion_id, role, comfort_weight)` i są dobrym fundamentem. Dodanie flagi `enabled` per wpis jest prostsze od osobnego silnika dla main/off-role. Nie rozszerzać puli automatycznie na wszystkie postacie, jeśli brakuje skonfigurowanej roli; UI powinno poprosić o jej uzupełnienie.

Off-role nie jest tożsame z autofillem. Sama rola rozegrana/wyznaczona przez matchmaking nie ujawnia, czy gracz otrzymał rolę poza swoimi zgłoszonymi preferencjami. Nie klasyfikować historycznych meczów jako autofill bez odpowiedniego sygnału. Tryb main/off-role może wynikać z porównania bieżącej roli z konfiguracją.

W MVP jeden model P(Win), personalizacja per rola i jedna polityka ryzyka. Najpierw ograniczenie puli i jawny komfort. Później można dodać preset ostrożniejszych preferencji dla off-role, ale musi zmieniać ranking preferencji, a nie arbitralnie modyfikować kalibrowane prawdopodobieństwo.

OTP skew jest korelacją wyników częstych i okazjonalnych graczy, nie bezpośrednim pomiarem mechanicznego progu wejścia. Występują efekty selekcji, umiejętności i cenzurowania historii; liczba 10 obserwacji w bazie nie oznacza wszystkich wcześniejszych gier na championie. Nie nakładać niezależnie kilku mocnych kar za niską praktykę, jeśli prywatny efekt i komfort już ją uwzględniają. Parametry i ich przyrostową wartość sprawdzać ablacjami poza treningiem.

## 4. GD@15, przewidywany WR i preferencje

Wprowadzić teraz rozdział trzech wielkości: `p_win` (prognoza wyniku), `expected_gd15` (prognoza early) i `recommendation_utility` (wynik rankingu według preferencji). W Fazie 4 GD@15 jest oddzielną kolumną z rozmiarem próby/niepewnością; w MVP preferencja early jest wyłączona.

Późniejszy ranking może mieć postać `U = p_win - lambda * risk + eta * clip(expected_gd15 / G, -1, 1)`, gdzie G ustala skalę złota, a eta jest jawnym kompromisem preferencji. U nie jest prawdopodobieństwem i nie podlega sigmoidowi ani formatowaniu jako procent wygranej. Jeśli użytkownik wybierze gorszy przewidywany WR za lepsze early, UI powinno pokazać ten kompromis.

GD@15 może być częścią modelu zwycięstwa, jeżeli używamy prognozy dostępnej przed meczem i współczynnik jest uczony oraz oceniany chronologicznie. Faktyczne GD@15 ocenianego meczu nie może trafić do modelu draftu: to wyciek przyszłości. OOF/as-of agregaty muszą również wykluczać bieżący i przyszłe mecze z prywatnej historii. Nie dodawać ręcznego bonusu early do już skalibrowanego logitu i nadal nazywać wyniku P(Win).

Obecny podział 60/40 wymaga doprecyzowania: jeśli nowsze 40% służy do uczenia wag i residual ML, nie jest końcowym testem. Potrzebne są późniejszy nietknięty test i wydzielone dane kalibracyjne/chronologiczne OOF. Ocena: log loss, Brier oraz krzywa kalibracji; Brier sam nie dowodzi lepszej kalibracji. Doświadczenie potwierdza rozdział funkcji, nie konkretnych wag.

Źródła: [kalibracja](https://scikit-learn.org/stable/modules/calibration.html), [walidacja i podziały czasowe](https://scikit-learn.org/stable/modules/cross_validation.html#time-series-split).

## 5. Lokalny profil zachowania i status sesji

Źródłem powinny być lokalnie zapisane oficjalne dane. Już teraz określić przechowywanie start/end czasu, roli, patcha, wyniku i statusu dostępności timeline. Analizy opisowe wdrożyć po MVP: wyniki przy przewadze/stracie @15, rozkład czasu gier i pozycja meczu w sesji.

Sesję można operacyjnie zdefiniować przez przerwę od końca poprzedniego do początku następnego meczu, np. 60 minut, lecz to parametr organizacyjny, nie miara zmęczenia. Przy historii tylko queue 420 mogą zniknąć gry w innych kolejkach; pokazywać sesję obserwowanych gier ranked, a nie pełną aktywność użytkownika. W Fazie 4 wystarczy neutralny licznik gier/czasu od początku sesji. Nie wnioskować o tilcie z kilku porażek ani nie obniżać z tego P(Win).

WR zależny od długości gry jest statystyką warunkową: długość jest wynikiem przebiegu meczu i nie jest znana w drafcie. Dane o grach, które dotrwały do 15 min, mają selekcję przetrwania. Długie sesje korelują z porą, doborem ról, poziomem rywali i kontynuowaniem gry po wyniku; nie identyfikują przyczynowego efektu zmęczenia. Małe przekroje wymagają liczników, przedziałów niepewności i ograniczonej liczby analiz, aby nie wybrać przypadkowych korelacji.

Model indywidualnych nawyków i jego użycie w scoringu odłożyć do czasu, gdy poprawa zostanie pokazana na kolejnych, niezależnych sesjach. Samo posiadanie czystych danych z API nie usuwa tych ograniczeń statystycznych.

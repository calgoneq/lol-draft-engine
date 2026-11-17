# Faza 5 na 40 000 gier — wynik i weryfikacja

Trening i jednorazowa ocena: 2026-11-16. Końcowe testy lokalne: 2026-11-17.

**Wynik:** nowe artefakty są gotowe. Wariant EU+NA+KR wybrano na wcześniejszej walidacji. Na nowym ślepym teście EU kalibracja nie poprawiła surowego silnika, residual LightGBM nie przeszedł bramki, a Dodge nie ma wystarczającego wsparcia. Nowy artefakt używa surowej matematyki i jawnego oznaczenia `NIEKALIBROWANE`; `ml.enabled=false`, `dodge_enabled=false`.

Nie obniżano progów ani nie strojono modelu po odczycie testu. Nie pobierano kolejnych gier z Riot API.

## Artefakty i brak przecieku

- `data/artifacts/16.22-40000`: macierze EU+NA+KR, priorytet EU dla side bias i popularności; wybrany wariant.
- `data/artifacts/16.22-40000-eu`: kontrola z macierzami i uczeniem wyłącznie z EU.
- `data/artifacts/16.22`: zachowany poprzedni eksperyment 12k; nie nadpisano go ani nie przeniesiono jego zaakceptowanej kalibracji na nowe macierze.
- Wszystkie 40 000 gier objęto podziałem czasowym. Macierze nie mogą korzystać z wszystkich 40 000 etykiet — są liczone tylko z najstarszego bloku.

| Blok globalny | Mecze | Zastosowanie |
|---|---:|---|
| matrix_train | 23 934 | Estymacja zamrożonych macierzy; EU-only używa 13 002 z tych gier |
| weight_train | 7 905 | Fit wag i chronologiczny OOF residualu |
| calibration | 5 513 | Wcześniejsza kalibracja/walidacja EU |
| nowy test | 2 381 | Jednorazowa ocena; 828 EU, 788 KR, 765 NA |
| purge | 267 | Mecze przecinające granice czasowe, wyłączone |

Po odrzuceniu niepełnych przypisań pięciu ról: 7904 gier treningowych w wariancie mieszanym, 4134 w EU-only; końcowa kalibracja ma 3076 gier EU. Residual otrzymał odpowiednio **5928 / 3101** przykładów z chronologicznym OOF `init_score`. Żaden mecz z testu nie został odrzucony za niepełne role.

Początek testu ograniczono przez `available_after_ms=1794772764503` poprzedniego modelu, tj. 2026-11-15 19:59:24.503 UTC. Pierwszy nowy mecz zaczyna się **2026-11-15 19:59:53.983 UTC**; ostatni kończy się **2026-11-16 14:57:03.818 UTC**. Przecięcie ID starego i nowego testu: **0**. W obu wariantach są identyczne globalne granice i ID oceny, z purge na każdej granicy.

Macierze, skalowanie/regularyzacja LR i chronologiczne foldy LGBM nie korzystają z późniejszych etykiet. Prywatne offsety są wyłączone w treningu i ocenie. `evaluation_players.parquet` przechowuje hashowane klucze graczy wyłącznie do bootstrapu, oddzielnie od cech. Model nie otrzymuje PUUID, champion one-hot ID ani statystyk wyniku ocenianego meczu. Powracający gracze między blokami są dopuszczeni jako część zadania przewidywania przyszłych meczów; nie jest to test generalizacji wyłącznie na nowych graczach.

Wagi regionów ustalone przed testem: EU 1, NA 0.6, Asia 0.35, inne 0.25. Macierze par i kompozycji w wariancie mieszanym używają wszystkich regionów najstarszego bloku; side/PR korzystają z EU. Nie estymowano wag regionalnych z testu.

## Krzywe uczenia i wybór regionów

[Protokół](phase5-40000-protocol.md) zapisano przed otwarciem testu. Krzywe zmieniają liczność **uczenia wag/residualu przy stałych starszych macierzach**. Są to zagnieżdżone próbki po hashu ID, następnie uporządkowane chronologicznie. Nie wybierano najlepszego punktu po wynikach krzywej: reguła wyboru porównuje pełne 100% prób.

Wspólna wcześniejsza walidacja EU: **1591 gier**; wcześniejszy fit kalibracji: **1480 gier EU**, z dodatkowym purge na wewnętrznej granicy. Poniżej logloss matematyki po kalibracji / z residualem:

| Wariant | Ułamek train | N train | Logloss math | Logloss +ML |
|---|---:|---:|---:|---:|
| EU-only | 25% | 1033 | 0.692591 | 0.692884 |
| EU-only | 50% | 2067 | 0.692666 | 0.692818 |
| EU-only | 75% | 3100 | 0.692715 | 0.692891 |
| EU-only | 100% | 4134 | 0.692555 | 0.692278 |
| EU+NA+KR | 25% | 1976 | 0.692304 | 0.692158 |
| EU+NA+KR | 50% | 3952 | 0.692349 | 0.692785 |
| EU+NA+KR | 75% | 5928 | 0.692339 | 0.692818 |
| EU+NA+KR | 100% | 7904 | 0.692369 | 0.692315 |

Pełny wariant mieszany ma niższy logloss i Brier matematyki, dlatego zgodnie z protokołem został wybrany **przed testem**. Różnica walidacyjnego logloss to tylko −0.000186, z przedziałami obejmującymi zero. To wybór wariantu, nie potwierdzenie istotnego transferu. Dodatkowa kontrola mieszana przy N=4134 daje logloss 0.692269 / 0.691775; nie służyła do zmiany wyboru lub parametrów. Różnice w macierzach pozostają także w tej kontroli, więc nie izoluje ona wyłącznie wpływu regionu przy identycznym zbiorze bazowym.

Krzywe nie pokazują monotonicznej poprawy residualu wraz z licznością. Samo zwiększenie próbki nie daje podstaw do włączenia ML.

![Krzywe uczenia na wcześniejszej walidacji EU](assets/phase5-40000-learning-curves.png)

Eksport: [SVG](assets/phase5-40000-learning-curves.svg), [PDF](assets/phase5-40000-learning-curves.pdf). Nie pokazano wiarygodnych pasm CI, ponieważ koncentracja klastrów graczy narusza założenia naszego ostrożnego progu. W JSON są punkty, przedziały diagnostyczne i pełne metryki.

## Nowy ślepy test EU — bramka wdrożenia

828 gier: EUN1 624, EUW1 204. ECE używa 10 stałych przedziałów prawdopodobieństwa; sama mała wartość ECE nie zastępuje logloss/Brier ani wsparcia ogona.

| Wariant | Model | Logloss ↓ | Brier ↓ | ECE ↓ |
|---|---|---:|---:|---:|
| wspólny | Stały prior EU z weight_train | 0.693354 | 0.250103 | 0.014885 |
| EU+NA+KR | Surowy silnik | **0.683962** | **0.245457** | 0.025811 |
| EU+NA+KR | Po kalibracji | 0.690586 | 0.248724 | 0.026166 |
| EU+NA+KR | Po kalibracji + LightGBM | 0.689636 | 0.248250 | 0.025079 |
| EU-only | Surowy silnik | 0.687072 | 0.246934 | 0.026109 |
| EU-only | Po kalibracji | 0.691928 | 0.249398 | 0.026299 |
| EU-only | Po kalibracji + LightGBM | 0.692634 | 0.249748 | 0.029998 |

**Kalibracja: odrzucona.** Wariant mieszany poprawia wynik względem stałego prioru, ale jest gorszy od surowego silnika w obu metrykach właściwych. Wagi kandydata pozostają w plikach audytowych, lecz loader ich nie stosuje (`quality_gate_failed`). Nie zmieniano teraz regularyzacji ani kalibratora na podstawie tej obserwacji.

**ML Check: odrzucone.** Poprawa względem kandydata matematycznego to 0.000950 logloss i 0.000474 Brier; progi wynoszą 0.001 i 0.0005. Ponadto przedziały różnic obejmują zero, klastry graczy są niewiarygodne do tej bramki, a sam kalibrowany silnik nie przeszedł swojego porównania. Odrzucony booster jest zapisany jako `residual_candidate.txt`; nie ma aktywacji Two-Stage Re-ranking.

**Dodge: wyłączone.** Tylko **1** testowa prognoza kalibrowanego kandydata znajduje się w symetrycznym ogonie <0.38 / >0.62, przy wymaganych co najmniej 100. Obserwowane 0 zwycięstw z 1 nie jest dowodem skuteczności alarmu; górna granica Wilsona wynosi 0.7935. Ani ten ogon, ani globalna kalibracja nie dają podstaw do włączenia alarmu.

Diagnostyka wszystkich regionów (2381 gier) dla mieszanego wariantu daje logloss 0.691106 → 0.691012 → 0.690723 i Brier 0.248987 → 0.248937 → 0.248792. Ta niewielka poprawa globalna **nie zastępuje osobnej bramki EU**. Pełne metryki per platforma są w raporcie JSON.

## Powracający gracze i przedziały niepewności

Bootstrap obejmuje całe spójne składowe grafu meczów po wszystkich dziesięciu graczach, także po zmianie roli lub strony. Wykonano 2000 powtórzeń ze stałym seed=16. Nie losujemy niezależnie wierszy uczestników i nie wybieramy arbitralnego „głównego gracza” meczu.

Na teście EU powstało **7 klastrów**, największy **622/828 = 75.1%** obserwacji; efektywna liczba klastrów to 1.61. Na walidacji: 5 klastrów, największy 83.3%. Zgodnie z wcześniejszą regułą (minimum 20, maksimum 25% w największym) **przedziały graczy są wyłącznie diagnostyczne**. Nie należy odczytywać ich jako wiarygodnej gwarancji pokrycia 95%. Nie rozcinano dużych komponentów, aby uzyskać korzystniejszy wynik.

Kontrolnie policzono bootstrap 21 bloków po maksymalnie 40 kolejnych meczów testowych. Spełnia on liczebnościowe kryterium, ale nie usuwa zależności między powracającymi graczami w różnych blokach. Oba sposoby są warunkowe na wyuczonych modelach — nie obejmują niepewności ponownego treningu.

Różnica to wynik pierwszego modelu minus drugi; liczby ujemne oznaczają poprawę:

| Porównanie | Δ logloss | Nominalny 95% zakres, gracze (niewiarygodny) | Nominalny 95% zakres, czas |
|---|---:|---|---|
| ML − kalibrowana matematyka, wariant mieszany | −0.000950 | [−0.006799, +0.000319] | [−0.002529, +0.000476] |
| Mieszany − EU-only, kalibrowana matematyka | −0.001341 | [−0.007444, −0.001160] | [−0.002572, −0.000166] |
| Mieszany − EU-only, z residualem | −0.002998 | [−0.014013, −0.002398] | [−0.004837, −0.001287] |

Dla ML − matematyka różnica Brier to −0.000474, przedział czasu [−0.001261, +0.000237], a graczy [−0.003391, +0.000163]. Dla transferu matematycznego: Δ Brier −0.000674, przedział czasu [−0.001289, −0.000089].

Wniosek: **transfer ma korzystne wyniki punktowe na tym EU teście, lecz nie został wiarygodnie potwierdzony przy uwzględnieniu zależności graczy**. Nie należy zamieniać dodatniego wyniku jednego bootstrapu w zgodę na ML. Ogólną motywację ostrożności przy zależnościach sieciowych opisuje [Leung, Network Cluster-Robust Inference](https://arxiv.org/abs/2103.01470); nie implementujemy jego algorytmu podziału grafu ani nie twierdzimy, że sam próg liczebności dowodzi niezależności.

## Runtime i weryfikacja

`config/my_pool.json` nadal zawiera tylko **Xayah (498), pinned=true**. Wildcard pozostaje włączony: do 2 propozycji przy przewadze ≥3 pp, kiedy Xayah jest dostępna, oraz do 5, gdy jest zabrana lub zbanowana. Obliczenia prywatnej historii obejmują wszystkie kwalifikujące patche. Na 2026-11-17 jeden z 198 zapisanych meczów wypadł już poza ruchome 90 dni; loader używa 197 — nie jest to filtr patcha 16.22.

Replay `swaps.json` na nowych macierzach przeszedł: 7 aktualizacji, FINALIZATION, błąd sumy Shapleya **2.78e−17**. Render 160×50 ma 35 linii. Widoczne `NIEKALIBROWANE`, wyłączone ML/Dodge i zachowane pierwotne locki. [Zapis widoku](assets/phase5-40000-dashboard.svg), [tekst](assets/phase5-40000-dashboard.txt).

`check-lcu --offline` potwierdził integralność NPZ schema 4, 173 championów i jednego maina. Nie potwierdza lokalnego klienta, lockfile, handshake ani gotowości lobby na Windowsie. Bieżący tryb HTTPS loopback bez CA jest jawnie raportowany; tego ustawienia nie zmieniano.

Pełny `uv run --locked pytest -q`: **215 passed in 9.42s**, z blokadą rzeczywistych połączeń sieciowych w testach. Nowe testy obejmują transytywne klastry graczy, resampling całych grup, blokadę zdegenerowanych CI, zagnieżdżone próbki, purge, identyczne ID porównań, zamrożenie przed pierwszym odczytem etykiet testowych i zakaz ponownego strojenia zużytego testu.

Wynik benchmarku 1000 pełnych analiz (200 na każdą rolę), bez bootstrapu plików i renderowania Rich, zapisano w `data/artifacts/16.22-40000/phase5/benchmark.json`. Scenariusz to pusty draft, obejmujący rekomendacje 10 slotów, CVaR, bany, Wildcard, flex oraz Shapley 1024 koalicji. **ML pozostaje wyłączone**, więc pomiar nie jest benchmarkiem aktywnego ML Check.

| Rola | Mediana ms | p95 ms | Max wall ms | Cykle >50 ms |
|---|---:|---:|---:|---:|
| BOTTOM | 11.078 | 21.367 | 60.060 | 1 |
| TOP | 10.016 | 18.575 | 38.836 | 0 |
| MIDDLE | 9.983 | 11.626 | 13.691 | 0 |
| JUNGLE | 10.205 | 19.749 | 64.173 | 2 |
| UTILITY | 10.168 | 45.362 | 394.667 | 8 |

To końcowy pomiar z 17 listopada: wszystkie p95 <50 ms, ale **11/1000 cykli przekracza 50 ms**. Najwolniejszy ma 394.667 ms wall, 34.772 ms CPU, 0 ms GC. Większość tego opóźnienia przypada poza wykonywanie procesu na CPU; sam pomiar nie identyfikuje konkretnego zadania systemowego. Wcześniejszy pomiar 16 listopada miał mediany 9.893–11.031 ms, najwyższe p95 16.265 ms, max 19.843 ms i 0/1000 przekroczeń. Nie wybieramy korzystniejszego wyniku jako gwarancji maksymalnej latencji. Nie zmieniano algorytmu ani ustawień modelu pomiędzy tymi pomiarami.

## Uruchomienie i odtwarzanie

Nowe artefakty wybieramy jawnie — domyślny katalog CLI nadal wskazuje zachowany eksperyment `16.22`:

```sh
uv run --locked python main.py dashboard --artifact-dir data/artifacts/16.22-40000 --replay tests/fixtures/lcu/swaps.json --role BOTTOM --interval 1
```

Trening został już wykonany. Ponowne identyczne wywołanie zwraca zapisany raport:

```sh
uv run --locked python main.py train-phase5 --artifact-dir data/artifacts/16.22-40000 --compare-eu-artifact data/artifacts/16.22-40000-eu
```

Audyt w `data/artifacts/16.22-40000/phase5/`: `pretest_manifest.json`, `learning_curves.json`, `frozen_before_test.json`, `report.json`, `model.json`, `weights.json`, `residual_candidate.txt`, `runtime_verification.json`, `benchmark.json`. Fingerprint wiąże protokół, parametry, macierze, splity, cechy i oddzielne klucze oceny zależności. Render wykresu tylko odczytuje zapisane wyniki i nie uczy modeli.

Ten test jest już zużyty. Następny eksperyment wymaga nowego, późniejszego okresu i nowego katalogu, z `--previous-artifact data/artifacts/16.22-40000` przy budowaniu macierzy. Minimalna granica to **1794841023819 ms**, po końcu obecnego testu; nie wolno wracać do granicy z eksperymentu 12k.

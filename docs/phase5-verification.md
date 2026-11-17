# Faza 5 — weryfikacja podejrzeń, kalibracja i residual ML, 2026-11-16

## Wynik wdrożenia

Globalny silnik matematyczny przeszedł ustaloną bramkę jakości dla **pełnych draftów ze znanymi rolami**. Zapisane wagi są ładowane przez bootstrap. ML poprawił metryki punktowo, ale poprawa jest za mała i niepewna; `[ml] enabled=false`. Alarm Dodge pozostaje wyłączony: test nie daje wsparcia w ogonie poniżej 0,38. Prywatny offset, niepełne drafty i niepewne role przeciwnika nie otrzymują automatycznie etykiety „skalibrowane”.

Raport maszynowy: `data/artifacts/16.22/phase5/report.json`. Parametry przed testem: `pretest_manifest.json`, zamrożone modele: `frozen_before_test.json`, wagi: `weights.json`, kontrakt wdrożenia: `model.json`. Odrzucony model pozostał jako `residual_candidate.txt` do odtwarzania wyniku; loader go nie uruchamia. Aktywny residual byłby ładowany wyłącznie z zaakceptowanego `residual.txt` i przy zgodnym hashu.

## Co faktycznie powodowało wysokie oceny niszowych picków

Przed zmianą ETL używał prostego posterioru `(wins + 50×0,5)/(n+50)`. Funkcja `hierarchical_strength` istniała, ale nie była połączona z ETL. Nie było więc w runtime fikcyjnych 50 gier Diamond; był niewystarczająco mocny neutralny prior i dopuszczanie dowolnego `n>0` w rankingu globalnym.

W najstarszym bloku jest **7188**, nie 6600 meczów. Weryfikacja dotyczy lokalnej próbki, nie zewnętrznej strony statystycznej:

| Champion / rola | n | Wygrane | PR w roli | Stary posterior bazowy | Nowy posterior bazowy |
|---|---:|---:|---:|---:|---:|
| Twisted Fate BOTTOM | 30 | 20 | 0,209% | 56,25% | 53,85% |
| Nasus MIDDLE | 46 | 30 | 0,320% | 57,29% | 54,79% |
| Brand BOTTOM | 76 | 46 | 0,529% | 56,35% | 54,55% |
| Xayah BOTTOM | 589 | 320 | 4,097% | 53,99% | 53,70% |

To posteriory bazowej siły, nie ostateczne P(win) całego draftu. Kalibracja dodatkowo ograniczyła wpływ tej składowej do około 0,255 jej dawnej wagi.

Nowa hierarchia:

```text
w_D = min(n_diamond, diamond_prior_cap)
p = (n_master*p_master + n_unknown*p_unknown + w_D*p_diamond
     + k0*tier_baseline_wr + k2*gamma*p_previous)
    / (n_master + n_unknown + w_D + k0 + k2*gamma)
```

Domyślnie `base_prior_mass=100`, `diamond_prior_cap=50`. Bez obserwacji Diamond jego masa wynosi 0. Poprzedni patch ma w tym artefakcie masę 0: nie wymyślamy nieistniejących danych.

Znana ranga przy pobraniu dotyczy kont z kohorty, nie wszystkich uczestników ich meczów. Spośród prawidłowych wierszy champion/rola: 9859 ma zaobserwowaną kohortę Master/GM/Challenger, 555 Diamond, 61 463 ma nieznany tier. Te ostatnie pozostają dowodem z meczów kohorty i nie są przemianowywane na Master/Diamond. MATCH-V5 nadal nie daje historycznej rangi. Liczniki i sumy zwycięstw per grupa są zamrożone w NPZ; runtime nie przelicza ich według nowszej kohorty.

Artefakt ma `schema_version=3`. Przebudowa zachowała podział i purge; nikt nie przesuwał granic po obejrzeniu wyników.

## Panel 3 i ostrożność rankingu

- `global_min_role_games=20`; brak osobnego progu PR. TF BOT, Nasus MID i Brand BOT pozostają kandydatami.
- Niewielka preferencja pewniejszej próby odejmowana jest **od utility**, nie od `p_win`: `global_confidence_weight × fitted_base_weight × posterior_base_std`, domyślnie współczynnik 0,35. Skala uwzględnia wagę bazową po kalibracji, aby nie nakładać nieproporcjonalnej kary na już stłumiony sygnał.
- To heurystyka ostrożności, nie przedział ufności P(win) całego draftu. Posterior nie uwzględnia pełnej zależności powtarzających się graczy.
- W 160×50 Panel 3 pokazuje `n` i PR. PR = obserwacje championa na roli / wszystkie obserwacje tej roli w bloku macierzy (zwykle dwie na mecz). W małym układzie skraca nazwy i pokazuje n w nawiasie.

## BanValue z kosztem alternatywnym

Dotychczasowe hovery sojuszników, istniejące picki/bany i osobista pula pozostają chronione. BanValue liczy teraz:

```text
net = expected_enemy_threat - opportunity_weight * access * ally_opportunity
```

`ally_opportunity` mierzy korzyść z obsadzenia wolnego naszego slotu kandydatem. Przed lockiem lokalnego ADC scenariusze obejmują Xayah/Jinx/Kai’Sę, ważone efektywnym komfortem. Zablokowane sloty nie dostają drugiej postaci. Na Blue `access=0,65`, na Red/nieznanej stronie 0,50; to jawna, konfigurowalna preferencja dostępu do picka, nie empiryczna prognoza zachowania sojusznika. `ban_opportunity_weight=1`.

Kalibracja usunęła ogólny współczynnik synergii z modelu P(win), ponieważ jego znak na treningu był niezgodny z założeniem. Aby spełnić osobną preferencję ochrony puli, `ban_pool_synergy_weight=1` zachowuje dodatni, wygładzony sygnał synergii jako koszt banu. Uzupełnia tylko część nieobecną już w modelu, bez podwójnego naliczania. Nie dodaje bonusu do skalibrowanego `p_win`. Rozbicie wyniku zawiera `expected_threat`, `ally_opportunity`, `pool_synergy_opportunity`, `opportunity_access` i `net_ban_value`.

Kandydaci z `net<=0` nie są rekomendowani. Skala 0–10 jest względna, po filtrach. Na kontrolnym pustym lobby Blue, bez hoverów, ranking bez kosztu zaczynał się od Lulu. Po uwzględnieniu kosztu i ochrony dodatniej synergii kolejność Top 5 wynosiła **Yunara, Jhin, Kog’Maw, Lulu, Kassadin**. To wynik tego stanu i artefaktu, nie stała czarna lista supportów.

## Podział czasowy i uczenie

| Blok | Mecze przypisane | Użyte do Fazy 5 |
|---|---:|---:|
| Macierze | 7188 | Tylko zamrożone agregaty; bez ponownego uczenia na ich wynikach |
| Uczenie wag | 2377 | 2375 pełnych draftów |
| Kalibracja | 1176 | 1175 pełnych draftów |
| Ślepy test | 1200 | 1200 pełnych draftów |

59 meczów przecinających granice czasu jest usuniętych przez purge Fazy 2. Dodatkowo 2 gry uczące wagi i 1 kalibracyjna nie miały pełnego, jednoznacznego obsadzenia pięciu ról na zespół. Nie są uzupełniane zgadywanymi rolami. Test to **1200 odrębnych meczów**, nie 2400 po odwróceniu perspektyw drużyn; powracający gracze nadal powodują zależności między meczami.

`calibrate_weights.py` dopasowuje `LogisticRegression(l1_ratio=0, C=1)` na bloku wag, ze skalowaniem wyznaczonym wyłącznie z jego danych. Składowe mają orientację korzystną dla Blue; współczynniki ujemne są usuwane i model jest ponownie dopasowywany. Nie obcinamy współczynników już po treningu. W tym przebiegu odpadły `ally` i `archetype`; wyłączony wcześniej SpikeTrap pozostał zerowy. Oddzielny późniejszy blok dopasowuje sigmoidową kalibrację z nieujemnym nachyleniem.

Efektywne wagi: base 0,255225; ally 0; opposition 0,573069; damage 1,746576; CC 0,444839; archetype 0; spike 0. Intercept Blue = −0,0587293. Zastępuje dotychczasowy prior strony, nie dodaje się do niego drugi raz. Dlatego po Fazie 5 pusty draft Blue pokazuje około **48,53%**, a nie wcześniejsze 49,34% z samego wygładzonego prioru. Taki pusty draft nadal jest oznaczany jako poza zakresem walidacji.

Prywatny Bayes jest wyłączony podczas globalnego treningu i testu. Bieżące 198 prywatnych gier nie może dostarczać przyszłych wyników historycznym meczom ewaluacyjnym. Poza treningiem pozostaje aktywny w aplikacji, lecz jego łączenie z globalnym modelem nie jest tu certyfikowane kalibracyjnie.

## Residual LightGBM

`train_residual.py`: `LGBMClassifier(objective="binary")`, bezpośrednio Polars, 60 drzew, learning_rate 0,025, 7 liści, depth 3, min_child_samples 150, L1 2, L2 25, subsample 0,8, colsample 0,75, `n_jobs=1`. Parametry były ustalone przed odczytem testu; nie użyto go do early stopping ani strojenia.

`init_score` powstaje w trzech chronologicznych foldach wewnątrz bloku uczenia wag. Każda predykcja pochodzi z modelu dopasowanego i skalibrowanego na wcześniejszych, zakończonych grach; mecze przecinające granice wewnętrzne również są usuwane. Pierwsza część jest rozgrzewką. Residual otrzymał **1782 gry** z prawidłowym OOF `init_score`, a nie przyszłą kalibrację z kolejnego bloku. Początkowe logity modelu globalnego nie są ponownie dodawane przez Booster przy predykcji: runtime jawnie wykonuje dodanie `base_logit + raw_residual` dokładnie raz.

Cechy to sumy/rozrzuty składowych kompozycji 10 championów, zamrożona bazowa siła i GD@15 z flagą braków, wsparcie próby i różnice siły per rola. Bez ID, one-hot championów, PUUID, wyników, rzeczywistego GD ocenianego meczu, długości tego meczu ani statystyk końcowych jako jego cech draftowych.

Testy sprawdzają brak wpływu przyszłych etykiet na wcześniejsze OOF `init_score`, a testy ETL brak wpływu zmienionych etykiet/timeline’ów holdoutu na macierze. Osobno sprawdzono składanie logitów, także dla Red Side.

## Wyniki ślepego testu

| Model | Logloss ↓ | Brier ↓ | ECE (10 stałych koszyków) ↓ |
|---|---:|---:|---:|
| Stały prior z bloku wag | 0,693810 | 0,250331 | 0,029596 |
| Silnik po shrinkage, przed uczeniem wag | 0,700179 | 0,253382 | 0,039449 |
| Silnik po uczeniu i kalibracji | **0,692416** | **0,249633** | **0,008593** |
| Kandydat z residual ML | 0,691709 | 0,249282 | 0,008323 |

Globalny silnik przeszedł bramkę: co najmniej 500 testowych gier, brak pogorszenia logloss/Brier względem surowego silnika, ECE ≤ 0,05. To pozytywny wynik tej walidacji, nie gwarancja kalibracji po zmianie patcha ani dowód silnej przewagi predykcyjnej. Wynik nadal jest bliski prostemu baseline’owi.

ML poprawił logloss o **0,000707**, Brier o **0,000351**. Przed testem wymagaliśmy co najmniej 0,001 / 0,0005 oraz górnych granic 95% przedziałów różnicy poniżej 0. Paired block bootstrap (1000 losowań bloków 40 kolejnych meczów) dał:

- Δ logloss: **[−0,002525; +0,000977]**;
- Δ Brier: **[−0,001255; +0,000489]**.

Wynik jest zgodny również z niewielkim pogorszeniem. Dlatego `ml.enabled=false`, mimo punktowej poprawy obu metryk. Bloki ograniczają wpływ bliskich czasowo gier, ale nie usuwają całej zależności między powracającymi graczami ani selekcji kohorty.

Po kalibracji **0** testowych scenariuszy znalazło się w ogonie `p<0,38` albo symetrycznie `p>0,62` dla przeciwnej drużyny. Bramka Dodge wymaga przynajmniej 100 takich meczów i potwierdzenia wyników w tym ogonie; nie przeszła. `dodge_enabled=false`.

## Runtime, Shapley i granice zastosowania

Wagi są powiązane z hashem artefaktu i kontraktu cech. Zmiana macierzy, cech kompozycji lub bazowych wag wyłącza stary model; `as_of` sprzed dostępności modelu również go nie ładuje.

Runtime wymaga jawnych przypisań ról przeciwnika (`locked_enemy_roles`) do oznaczenia pełnego, niepersonalizowanego scenariusza jako skalibrowany. Nawet bardzo ostry posterior flex nie jest obserwacją prawdziwej roli. Zwykły replay z inferowanymi rolami i osobistym offsetem nadal pokazuje `NIEKALIBROWANE`, mimo korzystania z dopasowanych wag globalnych.

Two-Stage Re-ranking jest podłączony, ale bieżący ML pozostaje wyłączony. Dla zaakceptowanego modelu jeden batch obejmuje stan + maksymalnie 15 kandydatów, z pierwszeństwem lokalnej puli i Wildcard. `num_threads=1`. Do ML trafiają tylko kompletne scenariusze: w drafcie 9/10 można sprawdzić kandydata uzupełniającego ostatni slot. Niepełne scenariusze są jawnie pomijane, ponieważ nie były walidowane. Kolumna `ML Check` pokazuje osobny wynik sprawdzenia.

Prywatny offset pozostaje osobną warstwą poza globalną kalibracją ML. Wildcard po zmianie prognoz ponownie sprawdza swój próg. Shapley jest dokładny dla matematycznego silnika; ewentualna resztka ML ma osobny jawny wiersz i nie jest arbitralnie rozdzielana między graczy. `sum(phi)+baseline+ml_delta` daje wtedy końcowy logit. Gdy ML jest wyłączony, dotychczasowy bilans pozostaje bez zmiany.

## Weryfikacja i wydajność

Pełny `pytest`: **174 passed**. Przeszedł także rzeczywisty `dashboard --replay` na `swaps.json`, podgląd 160×50 oraz test kompaktowego układu. Testy obejmują koszt synergii również wtedy, gdy jej współczynnik P(win) został przez kalibrację wyzerowany, i zachowują ochronę hoverów.

Rozszerzony benchmark: 200 iteracji na rolę po rozgrzewce, 1000 pełnych cykli silnika; bez I/O i renderowania Rich:

| Rola | Mediana ms | P95 ms | Max ms | Cykle >50 ms |
|---|---:|---:|---:|---:|
| BOTTOM | 17,456 | 23,629 | 60,467 | 1/200 |
| TOP | 11,979 | 12,304 | 12,555 | 0/200 |
| MIDDLE | 12,048 | 19,864 | 102,454 | 1/200 |
| JUNGLE | 12,016 | 12,130 | 12,933 | 0/200 |
| UTILITY | 12,177 | 12,410 | 14,367 | 0/200 |

P95 spełnia budżet 40–50 ms, lecz nie ma gwarancji dla każdej pojedynczej klatki: wystąpiły dwa skoki >50 ms, a wcześniejszy krótki przebieg miał jeden skok do 130 ms. Benchmark pokazuje teraz również CPU P95 i liczbę przekroczeń. Nie przypisujemy tych skoków konkretnej przyczynie bez profilowania.

Osobny pomiar **odrzuconego** kandydata ML, diagnostycznie bez włączania go w konfiguracji: 100 batchy po 16 pełnych scenariuszy, budowanie cech + jedna predykcja. Mediana **0,472 ms**, P95 **0,524 ms**, maksimum **0,678 ms**. Budżet ML <15 ms spełniony na tym Macu.

## Komendy i dalsze dane

```sh
uv run --locked python main.py engine-check
uv run --locked python main.py train-phase5
uv run --locked python main.py benchmark --iterations 200
uv run --locked python main.py dashboard --replay tests/fixtures/lcu/swaps.json --role BOTTOM --interval 1
uv run --locked pytest -q
```

Powtórne `train-phase5` dla tego samego protokołu zwraca zapisany raport; nie stroi ponownie na teście. Zmieniony protokół w tej samej lokalizacji jest odrzucany. Nie nadpisuj zatwierdzonych macierzy przy eksperymentach: do kolejnych porównań zbierz nowy, nietknięty okres testowy i buduj artefakty w nowym katalogu. Dane obecnego testu są już znane i nie mogą ponownie służyć jako „ślepy test” kolejnych pomysłów.

Integracja z prawdziwym LCU/Vanguard na Windows pozostaje do sprawdzenia na PC.

Źródła kontraktów bibliotek: [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html), [kalibracja prawdopodobieństw](https://scikit-learn.org/stable/modules/calibration.html), [LGBMClassifier i init_score](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMClassifier.html). Metryki i liczności powyżej pochodzą wyłącznie z lokalnych danych i wykonanego treningu.

# LoL Draft Engine

Personal terminal draft analysis project. **Phases 0–5 are implemented; real LCU integration on Windows remains pending.** This includes metadata, read-only draft diagnostics, Riot API history/meta collection, chronological ETL, the NumPy engine and a four-panel Rich dashboard. The new 40,000-game regional experiment is complete: calibration, residual ML and Dodge failed their deployment gates, so the new artifact uses the uncalibrated mathematical engine. The earlier 12,000-game result is preserved separately. The main specification is `technika_v2.txt`.

**Windows:** [Instrukcja instalacji i pierwszych gier](WINDOWS.md) prowadzi od pobrania repozytorium do testu z botami, w normalnym drafcie i SoloQ.

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/). This checkout selects Python 3.12 using `.python-version`; dependencies are recorded in `uv.lock`.

On macOS, install the LightGBM runtime dependency once:

```sh
brew install libomp
```

From the project directory:

```sh
uv sync --locked
uv run --locked python main.py check
uv run --locked pytest -q
```

The local `.env` is ignored by Git. For a fresh checkout, copy `.env.example` to `.env` if it does not exist and add your key locally. Public metadata commands do not require a key. The check command reports whether a key is configured without printing it or attempting authentication. The current installation's Personal Key has separately passed authenticated LEAGUE-V4 and MATCH-V5 smoke checks; see `docs/riot-registration.md`.

Configuration precedence is process environment > project `.env` > `config/settings.toml` > model defaults. The supported environment variables are `RIOT_API_KEY`, `RIOT_PLATFORM`, `RIOT_ROUTING` and `LOL_PATH`. Paths are anchored to this project, not the current shell directory. Settings reject unknown fields, nonfinite numbers and invalid numeric ranges. A missing settings file is an error.

`config/my_pool.json` identifies `calgoneq#EUNE`; the configured platform/routing is `eun1`/`europe`. BOTTOM is restricted to pinned Xayah only; off-roles use the configured Safe meta filter and Top 5 ranking. History collection includes all qualifying champions/roles independently of this pool. Champion IDs are Riot IDs, not matrix offsets.

## Generate Phase 0 artifacts

```sh
uv run --locked python main.py metadata
```

For a reproducible patch pair:

```sh
uv run --locked python main.py metadata --version 16.22.1 --previous-version 16.21.1
```

Outputs under `data/artifacts/`:

- `champion_map.json`: IDs, display names and Data Dragon keys; reverse lookup keys are lowercase. The Python loader restores integer ID keys.
- `items.json`: versioned Data Dragon item metadata.
- `patch_diff.json`: compared versions, coverage status, sources, per-champion gamma and reasons for detected changes.

Use `--output-dir PATH` to write elsewhere. Writes replace each artifact atomically, and failed/invalid champion downloads do not overwrite an existing map. Existing maps are read as cached snapshots; regenerate explicitly after a patch. Data Dragon's latest published build is not necessarily the active version of every regional client.

## How patch discounts work

The resolver selects the newest build of the preceding **distinct major/minor patch**, relative to the requested current version. It sorts versions numerically and supports season rollover. An explicit version pair avoids a redundant versions request. Same-patch or reversed comparisons are rejected.

The detector compares base stats, full ability data and passive mechanics by Riot champion ID. It ignores artwork and level-up UI metadata. Defaults are `0.90` when no change is detected, `0.25` for a detected change, and `0.0` for a new champion with no prior history. These are conservative heuristics, not calibrated estimates of balance impact.

Data Dragon does not expose every ability scaling change. `config/patch_overrides.json` supplies reviewed direct champion changes from Riot's patch notes, including the 16.21.1 → 16.22.1 pair. Mel's midscope uses `0.15`. Overrides can only reduce the discount factor. Each review is tied to the exact two builds; new patches and hotfix builds emit a warning and report `data_dragon_only` until reviewed.

To review a new pair, add its exact versions, official patch-note source and changed Riot champion IDs with reasons and gamma values to the overrides file. Do not count changes exclusive to ARAM or Classic as ranked Summoner's Rift changes. Review all direct champion changes, including ratios hidden behind unchanged Data Dragon templates.

This detector does **not** infer item-to-champion effects, system-wide metagame shifts, or changes omitted from both data and the reviewed notes. Item influence needs match/build data from later phases or explicit champion overrides. High gamma means “no change detected,” not proof of unchanged gameplay.

`config/champion_traits.json` contains 25 starter heuristic entries, with a validated fallback. Unlisted range is `null` (unknown), not automatically melee. These are editable starting values, not empirical ratings; role-specific features and HardCC arrive with Phase 2 ETL.

## Verification

The default pytest suite is deterministic and blocks outbound socket connections. Fixed Data Dragon fixtures cover real ability-only changes; tests also cover curated overrides, patch/build ordering, new champions, passive changes, invalid settings, environment precedence, failed HTTP requests and atomic writes. Run `main.py metadata` separately for a real network smoke check.

API registration and key setup are described in [docs/riot-registration.md](docs/riot-registration.md). Registration and approval are external account steps and are not implied by passing local tests.

## Phase 1: LCU diagnostics and offline replay

Run a complete synthetic draft scenario without League installed:

```sh
uv run --locked python main.py replay tests/fixtures/lcu/swaps.json
```

Check the local client once, or watch draft changes until Ctrl+C:

```sh
uv run --locked python main.py lcu --once
uv run --locked python main.py lcu
```

With no client running, the command reports `disconnected (client_not_found)`; watch mode keeps trying. The public Riot API key is not used for LCU. Credentials are discovered from `LOL_PATH` (installation directory or lockfile), LeagueClient/LeagueClientUx process arguments, or the configured OS installation path. Set `LOL_PATH` in `.env` for a nonstandard Windows install.

The connector only permits GET requests to two endpoints on `https://127.0.0.1`: `/lol-gameflow/v1/session` and `/lol-champ-select/v1/session`. Environment proxies and redirects are disabled. The isolated local client accepts LCU's self-signed certificate by default; `lcu.ca_bundle` optionally supplies a trusted certificate bundle. Public Riot/Data Dragon clients retain normal TLS verification. Credentials never appear in diagnostic output or captures.

The parser separates hover, selected champion and completed lock; empty roles and unproven sides remain unknown. It preserves original observed locks across pick-order changes and FINALIZATION trades, while current slots show their current champions. Attaching after locks or reconnecting marks history as incomplete. Simultaneous actions share an order group: polling does not invent exact within-group lock times. Counter/timer ticks do not cause output refreshes.

To record a real session on the Windows PC:

```sh
uv run --locked python main.py lcu --capture data/raw/lcu/custom-draft-01.jsonl
uv run --locked python main.py replay data/raw/lcu/custom-draft-01.jsonl
```

Start capture before champion select and stop it after leaving the draft. Files are created exclusively, so use a different filename for each capture. An allowlist removes player names, Riot IDs, PUUIDs, summoner/account IDs, chat and unrecognized fields; game IDs become local sequence numbers. Captures stay under the ignored `data/raw/` directory. See [the Windows verification procedure](docs/phase1-verification.md) for the remaining integration acceptance steps.

Data format references: [Riot Data Dragon documentation](https://developer.riotgames.com/docs/lol#data-dragon) and [patch 26.22 notes](https://www.leagueoflegends.com/en-us/news/game-updates/league-of-legends-patch-26-22-notes/).

## Phase 2: Riot history, meta collection and ETL

```sh
# Full configured private window: 90 days, at most 500 recent match IDs.
uv run --locked python main.py history
# Bounded meta sample from currently ranked players; exact patch filter.
uv run --locked python main.py collect-meta --patch 16.22 --max-players 3 --matches-per-player 10 --max-matches 30 --timeline-limit 10
uv run --locked python main.py build-matrices --patch 16.22
```

Private exports are `data/raw/private/my_games.parquet` and `my_timeline_features.parquet`; `history_metadata.json` records counts, window and quality. Use `history --limit 5` for a small API check: it replaces the private export with that smaller window while preserving the full shared cache. Re-run without `--limit` to restore the full export. Completed resources are reused; reruns still resolve ACCOUNT-V1 and list current IDs. No daily key regeneration is required for the configured Personal Key.

This private repository includes both personal Parquet snapshots (198 games). `my_games.parquet` supplies the existing personal Bayesian adjustments; `my_timeline_features.parquet` adds descriptive lane observations. The dashboard shows **your GD@15 and n beside meta GD@15 and n**, for each champion/role. Your value is the arithmetic mean of valid observations within the configured 90-day window at startup; the meta value is the existing smoothed estimate from matrix-training games. These are different populations, not a direct estimate of your advantage over Master+. Missing measurements display `— (0)`.

This display does not change `p_win`, utility, calibration or ML. The existing 45-day decay still belongs to the Bayesian outcome model; it is not applied again to the descriptive gold average. The dashboard reads personal data at startup and does not automatically fetch completed games. To update after playing, run `history` with your locally configured Riot key and restart the dashboard. Copy **both** exports together if transferring a newer snapshot manually. See [personal lane diagnostics](docs/personal-lane-diagnostics.md) for the chronological experiment and its inconclusive result.

The SQLite queue tracks match/timeline retries independently. Raw JSON is compressed; Parquet writes and cache writes are atomic per file. Run collectors sequentially when using separate CLI processes. Application limits, method limits and 429 Retry-After all constrain requests; larger MATCH-V5 method limits do not override the Personal Key's application budget.

Meta shards live under `data/raw/meta/patch=<patch>/`. Default ETL outputs live under `data/artifacts/<patch>/`: `engine_cache.npz`, `metadata.json`, `splits.parquet`, `training_observations.parquet` and `evaluation_features.parquet`. The oldest 60% builds aggregates, followed by 20% weight-training, 10% calibration and 10% final test; games crossing block boundaries are purged. At least 10 distinct start times are required, and much larger samples are needed for useful modeling. Exported aggregate values are not yet calibrated draft predictions.

See [Phase 2 contracts and validation](docs/phase2-verification.md) for definitions, missing-data handling, patch/cohort limitations, timeline sampling and the feature allowlist for later ML.

## Phase 3: NumPy draft engine

```sh
uv run --locked python main.py history-report
uv run --locked python main.py engine-check
uv run --locked python main.py engine-replay tests/fixtures/lcu/swaps.json --role BOTTOM
uv run --locked python main.py engine-replay tests/fixtures/lcu/swaps.json --role MIDDLE
uv run --locked python main.py benchmark --iterations 50
```

These diagnostics use local artifacts and require neither a game client nor new API requests. BOTTOM is limited to pinned Xayah only; other roles use the Top 5 eligible Auto-Fill Safe candidates. The configurable activity gate affects eligibility and comfort, independently of Bayesian time decay. Calibration is validated only for complete global drafts with known roles; private adjustments and partial drafts remain outside that scope. The dodge alert is disabled.

See [Phase 3 contracts and validation](docs/phase3-verification.md) for personal history coverage, fallback filters, exact attribution, benchmark results and remaining integration limits.

## Phase 4: Rich dashboard (live and offline)

```sh
# Offline on Mac; Ctrl+C stops replay. Final frame remains visible on completion.
uv run --locked python main.py dashboard --replay tests/fixtures/lcu/swaps.json --role BOTTOM --interval 1
# Off-role recommendations:
uv run --locked python main.py dashboard --replay tests/fixtures/lcu/swaps.json --role MIDDLE --interval 1
# Live read-only LCU on the PC; reconnects automatically:
uv run --locked python main.py dashboard
# One local snapshot, also works without an installed client:
uv run --locked python main.py dashboard --once
```

Use a terminal of at least 132×42 characters (160×50 recommended) for all four panels together; smaller terminals use stacked panels. Rendering follows semantic draft changes and connection/gameflow transitions. There is no periodic animation or ticking session clock. The session counter counts only ranked game starts actually observed in `InProgress`, not draft entries or inferred wins/losses. `--role` is restricted to replay.

BOTTOM recommendations contain only pinned Xayah. A separate optional **Wildcard** section uses reviewed simple ADCs with sufficient Master+ support: up to two at +3 pp when Xayah is available, or up to five when she is unavailable. It never adds champions to `my_pool.json`.

The earlier Phase 5 artifact uses schema 3; the new regional artifacts use schema 4. Evaluated artifacts cannot be overwritten. Build changes into a new `--output-dir`, using a fresh test period and `--previous-artifact` pointing to the latest evaluated run. Raw GD means remain available, while runtime and evaluation features both use the same shrunk expectation. See [Phase 4 verification and model changes](docs/phase4-verification.md).


## Phase 5: trained weights, residual validation and deployment gates

```sh
uv run --locked python main.py train-phase5 --artifact-dir data/artifacts/16.22-40000 --compare-eu-artifact data/artifacts/16.22-40000-eu
uv run --locked python main.py engine-check --artifact-dir data/artifacts/16.22-40000
uv run --locked python main.py benchmark --artifact-dir data/artifacts/16.22-40000 --iterations 200
uv run --locked python main.py dashboard --artifact-dir data/artifacts/16.22-40000 --replay tests/fixtures/lcu/swaps.json --role BOTTOM --interval 1
```

The 40,000-game dataset uses chronological blocks 23934/7905/5513/2381, with 267 boundary-crossing matches purged. Matrices use only the oldest block, not all 40,000 labels. The later test starts after every game in the earlier test; there is zero test-ID overlap. No present-day private history enters historical evaluation features. EU-only uses EU-only matrices and training, with exactly the same global cutoffs and EU evaluation IDs as the pooled variant.

Validation-only learning curves selected EU+NA+KR before opening the new test. On its 828 EU test games, raw/calibrated/residual logloss was 0.683962/0.690586/0.689636; Brier was 0.245457/0.248724/0.248250. Calibration failed the raw-engine comparison. Residual improvement missed the fixed effect thresholds and uncertainty gates. Player-aware clustering found only seven connected components, the largest containing 75.1% of EU test games, so those intervals cannot support deployment. There was only one calibrated prediction in the Dodge tail. All three gates failed; rejected fitted weights and residuals are retained for audit but not applied in the new artifact.

Use the explicit `--artifact-dir` above for the new data. CLI defaults still point to the preserved `16.22` experiment. The old 12,000-game calibration passed its own test; that result does not certify the new matrices. See the [40k protocol](docs/phase5-40000-protocol.md), [results and runtime verification](docs/phase5-40000-verification.md), and [learning curves](docs/assets/phase5-40000-learning-curves.png).

Panel 3 keeps niche picks with at least 20 role games, shows sample support and uses a mild uncertainty preference separately from `p_win`. BanValue now subtracts our lost opportunity, including positive synergy with the local pool. Model artifacts are bound to the frozen feature contract. An identical `train-phase5` rerun returns the saved report; a changed protocol requires a fresh untouched test period and a new artifact directory.

See [earlier Phase 5 methods and results](docs/phase5-verification.md) for the original 12k experiment, residual OOF construction and the ban opportunity calculation.


## Regional collection and Xayah-only pool (2026-11-16)

The collector supports `--platforms eun1 euw1 na1 kr`: EU MATCH-V5 requests share one regional limiter; Americas/Asia run independently. `--target-games` includes the existing 12,000 games. `--dry-run` is strictly offline. Use a single collector process per API key.

BOTTOM now has only pinned Xayah. Wildcard offers up to two picks at +3 pp when she is available, or up to five safe alternatives when she is unavailable. Jinx is a Wildcard candidate, not a main; Kai’Sa and Kog’Maw are outside the conservative whitelist. The historical games remain available to private Bayes.

See [regional verification, overnight command, EU weighting and fresh-test contract](docs/multiregion-verification-2026-11-16.md). Current ML/Dodge deployment flags are unchanged.


## Before playing: LCU preflight

The private GitHub repository includes the files required to run the 40k dashboard **and both personal Parquet files**. Follow [WINDOWS.md](WINDOWS.md) to install and test it. A fresh clone or ZIP includes the personal history layer and your lane statistics; no separate transfer is needed. The local dashboard works without a Riot API key. The `.env` and raw API cache remain local.

After logging into the League client, run these commands from the project directory:

```powershell
uv run --locked python main.py check-lcu --artifact-dir data/artifacts/16.22-40000
uv run --locked python main.py dashboard --artifact-dir data/artifacts/16.22-40000
```

`check-lcu` verifies the matrices, split, champion metadata and primary pool, then checks HTTPS and authentication through the local gameflow endpoint. Exit 0 means ready to observe lobby or draft. `--offline` checks files and the CA configuration. To replay the Xayah first pick scenario on Windows or macOS, add `--replay tests/fixtures/lcu/xayah_first_pick.json --interval 3` to the dashboard command.

The existing loopback certificate mode is reported accurately: without `lcu.ca_bundle`, HTTPS is used but CA verification is disabled. A configured CA is validated; TLS failures do not trigger an insecure fallback.

Panel 2 now shows a short explanation for the leading local pick and inline reasons for Wildcards. Signs summarize weighted mathematical components in the current draft; `linia ?` means no opponent is assigned to that lane. They do not change P(win), utility or ranking and are not percentage-point attributions. See [preflight and pick-reason verification](docs/preflight-and-pick-reasons-2026-11-16.md).

# LCU Phase 1 scenarios

All five JSON files are **synthetic** (`source: synthetic`), authored on 2026-11-15. No League client was available on the development Mac. These files test behavior; they do not establish that every payload shape matches a current Windows client.

- `soloq_blue.json`: lobby → planning → hover → active unconfirmed pick → lock → counter-only update → enemy lock; ban sentinels and hidden enemy roles.
- `soloq_red.json`: Red Side, nonzero local cell ID, attachment after first lock.
- `custom_unknown.json`: missing roles/side evidence, null lists and spells.
- `swaps.json`: pending pick-order swap, reassignment before locks, completed picks, FINALIZATION trade with mutated action champions.
- `reconnect.json`: client unavailable/recovered, draft exit, new game reusing action IDs.

The wrapper contains `schema_version`, `source`, `description` and ordered `frames`. Each frame has `status`, `gameflow` and `session` snapshots; `replay` uses the same tracker as live polling. The JSONL capture format additionally includes capture time and explicit provenance on every line.

API shape references consulted:
- [Riot's LCU overview](https://developer.riotgames.com/docs/lol#league-client-api).
- [Extracted OpenAPI schema](https://www.mingweisamuel.com/lcu-schema/lcu/openapi.json). This is a community extraction, not a stability guarantee from Riot; newer pick-order fields must be checked on the real client.

Windows captures remain under ignored `data/raw/lcu/`. After reviewing them, add a few anonymous fixtures here with `source: live_lcu`, capture provenance and scenario descriptions. Never relabel synthetic fixtures as real captures.

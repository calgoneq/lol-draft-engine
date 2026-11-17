# Recorded Data Dragon fixtures

Five selected champions (Ahri, Aurelion Sol, Corki, Kayle, Mel) from Riot's `en_US/championFull.json` for builds 16.21.1 and 16.22.1, retrieved on 2026-11-14. Only `key`, `name`, `stats`, `spells` and `passive` are retained.

Sources:
- https://ddragon.leagueoflegends.com/cdn/16.21.1/data/en_US/championFull.json
- https://ddragon.leagueoflegends.com/cdn/16.22.1/data/en_US/championFull.json

The fixture pair demonstrates both visible ability-only cooldown changes (Kayle) and changes absent from these fields (Corki and Aurelion Sol), which require patch-note overrides. Unit tests must never refresh these automatically.

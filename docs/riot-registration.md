# Riot Developer Portal registration

Status (2026-11-15): the user confirmed a Personal Key for LoL Draft Engine. The key is configured in the ignored local `.env`. Authenticated LEAGUE-V4 and MATCH-V5 match/timeline requests returned HTTP 200. Response headers reported application limits of 20 requests/second and 100 requests/120 seconds. The portal lists the ACCOUNT-V1, LEAGUE-V4 and MATCH-V5 methods needed by this project. No credential is stored in this document.

Method limits in the portal apply alongside the application limit, not instead of it. The collector must obey all relevant response headers and Retry-After. This Personal Key does not require the daily renewal associated with Development Keys.

Use the [Riot Developer Portal](https://developer.riotgames.com/) and select a personal project. Riot's [portal guide](https://developer.riotgames.com/docs/portal) explains registration and development keys.

- Product Name: **LoL Draft Engine**
- Product Group: **Default Group** for a solo developer, or an existing group you own if collaborators need access.
- Product URL: leave blank; this is a local terminal application with no public site.
- Product Game Focus: **League of Legends**

Suggested description, reflecting the current prototype and planned features:

> LoL Draft Engine is a personal, non-commercial desktop terminal application for studying ranked League of Legends drafts and my own champion performance. It is currently a local prototype with metadata collection implemented; match collection and draft analysis are planned next.
>
> I plan to use ACCOUNT-V1 to resolve my own Riot ID, LEAGUE-V4 to identify ranked cohorts for statistical sampling, and MATCH-V5 to retrieve match histories, match details, and a limited sample of timelines. These records will support aggregate champion-and-role statistics, matchup and synergy estimates, and analysis of my own match history. Data Dragon provides champion IDs, names, items, and versioned metadata.
>
> The application will store data locally, deduplicate downloaded matches, and respect API rate limits and Retry-After responses. It will not redistribute API keys or provide an API proxy.
>
> During champion select, a planned read-only connection to the local League Client API will display statistical comparisons using visible picks, bans, and my selected champion pool. It will not reveal hidden player identities, read game memory, inject code, or automate picks, bans, or other client actions. Statistical estimates will inform my own decisions rather than perform actions for me.
>
> The intended scope is personal use, without a public website, monetization, or distribution.

Once a key is available, enter it as `RIOT_API_KEY` in the project's ignored `.env`, and run `uv run --locked python main.py check`. This verifies local loading only; authenticated Riot requests will be implemented with the Phase 2 collector. Product approval is determined by Riot.

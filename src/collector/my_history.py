"""Private ranked history from an explicitly configured Riot ID; no cached PUUID trust."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import polars as pl

from src.collector.riot_api import RiotAPI
from src.collector.storage import MatchStore, atomic_parquet
from src.common.config import AppConfig, RAW_DATA_DIR
from src.common.files import write_json
from src.common.metadata import PlayerPool
from src.etl.features import GAME_SCHEMA, TIMELINE_SCHEMA, extract_timeline, flatten_match, frame_of, match_rejection


async def collect_history(config: AppConfig, pool: PlayerPool, *, api: RiotAPI | None = None,
                          root: Path = RAW_DATA_DIR, limit: int | None = None,
                          now: datetime | None = None, progress: Callable[[str],None] = print) -> dict:
    if api is None:
        async with RiotAPI(config) as client:
            return await collect_history(config,pool,api=client,root=root,limit=limit,now=now,progress=progress)
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError('History as-of time must include a timezone')
    settings = config.collector
    start = now - timedelta(days=settings.max_history_days)
    if settings.history_reset_at:
        reset = settings.history_reset_at
        if reset.tzinfo is None:
            raise ValueError('history_reset_at must include timezone, e.g. 2026-10-01T00:00:00Z')
        start = max(start,reset)
    if start >= now:
        raise ValueError('History window is empty')
    limit = settings.max_matches if limit is None else min(limit, settings.max_matches)
    if limit <= 0:
        raise ValueError('History limit must be positive')
    account = await api.account(pool.game_name, pool.tag_line)
    puuid = account['puuid']  # Resolve on every run, irrespective of my_pool.puuid.
    ids = await api.match_ids(puuid,start_time=int(start.timestamp()),end_time=int(now.timestamp()),limit=limit)
    progress(f'History: {len(ids)} ranked match IDs; resolving details and timelines.')
    store = MatchStore(root, api.scope)
    games, timeline_rows, rejected = [], [], Counter()
    try:
        for index, mid in enumerate(ids,1):
            match = await api.resource(store,mid,'match')
            if match is None:
                rejected['match_unavailable'] += 1; continue
            reason = match_rejection(match,start_ms=int(start.timestamp()*1000),end_ms=int(now.timestamp()*1000),queue=settings.queue_id)
            if reason:
                rejected[reason] += 1; continue
            rows = [r for r in flatten_match(match) if r['puuid'] == puuid]
            if len(rows) != 1:
                rejected['account_not_in_match'] += 1; continue
            games.extend(rows)
            timeline = await api.resource(store,mid,'timeline')
            status = store.state(mid)['timeline_status'].lower()
            timeline_rows.extend(r for r in extract_timeline(match,timeline,tolerance_ms=settings.timeline_tolerance_ms,missing_status=status) if r['puuid']==puuid)
            if index % 10 == 0 or index == len(ids):
                progress(f'History: processed {index}/{len(ids)}, retained {len(games)} games.')
        games_df = frame_of(games,GAME_SCHEMA).sort(['game_start_ms','match_id'])
        # Descriptive current-history weight only. Training must recompute weights as-of its own cutoff.
        games_df = games_df.with_columns(
            ((pl.lit(int(now.timestamp()*1000))-pl.col('game_start_ms')) / 86400000).alias('age_days')
        ).with_columns(((-pl.col('age_days') * 0.6931471805599453 / config.engine.personal_history_half_life_days).exp()).alias('history_weight'))
        timeline_df = frame_of(timeline_rows,TIMELINE_SCHEMA).sort(['match_id','puuid'])
        output = root / 'private'
        atomic_parquet(games_df,output / 'my_games.parquet')
        atomic_parquet(timeline_df,output / 'my_timeline_features.parquet')
        summary = dict(schema_version=1,source='riot_api',riot_id=f'{pool.game_name}#{pool.tag_line}',
                       platform=config.league.platform,routing=config.league.routing,as_of=now.isoformat(),start=start.isoformat(),
                       requested_limit=limit,match_ids=len(ids),games=len(games),rejected=dict(rejected),
                       timeline_statuses=dict(Counter(r['timeline_status'] for r in timeline_rows)),
                       half_life_days=config.engine.personal_history_half_life_days,
                       historical_rank_available=False,patches=sorted({r['patch'] for r in games}),
                       api_requests=api.requests,api_scope=api.scope)
        write_json(output / 'history_metadata.json',summary)
        return summary
    finally:
        store.close()

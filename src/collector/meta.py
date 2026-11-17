"""One writer, parallel regional workers, persistent deduplication and bounded sampling."""
from __future__ import annotations

import asyncio
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path

import polars as pl

from src.collector.riot_api import RiotAPI, RiotApiError
from src.collector.storage import MatchStore, atomic_parquet
from src.common.files import write_json
from src.common.regions import PLATFORMS, match_platform, with_regions
from src.etl.features import GAME_SCHEMA, TIMELINE_SCHEMA, extract_timeline, flatten_match, frame_of, match_rejection, patch_of


@contextmanager
def writer_lock(root):
    """OS releases the lock on Ctrl+C/crash; never delete a possibly locked inode."""
    root.mkdir(parents=True, exist_ok=True)
    with (root/'meta-writer.lock').open('a+b') as handle:
        try:
            if os.name == 'nt':
                import msvcrt
                handle.seek(0);handle.write(b'0');handle.flush();handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise ValueError('Another meta collector is writing this data directory') from None
        try:
            yield
        finally:
            if os.name == 'nt':
                handle.seek(0);msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def migrate_exports(output):
    """Add routing columns without touching values, IDs, row order or private history."""
    changed = 0
    for directory in ('games', 'timelines'):
        for path in sorted((output/directory).glob('*.parquet')):
            frame = pl.read_parquet(path)
            if not {'platform', 'region'} <= set(frame.columns):
                atomic_parquet(with_regions(frame), path);changed += 1
    return changed


def inventory(root, patch, platforms):
    """Strictly offline; does not construct an API client or mutate the database."""
    output=root/'meta'/f'patch={patch_of(patch)}'
    counts={};samples=0
    if list((output/'games').glob('*.parquet')):
        rows=with_regions(pl.scan_parquet(str(output/'games/*.parquet'),missing_columns='insert')).select('match_id','platform','region').unique().collect()
        counts=dict(rows.group_by('platform').len().iter_rows())
    if list((output/'timelines').glob('*.parquet')):
        samples=pl.scan_parquet(str(output/'timelines/*.parquet'),missing_columns='insert').select(pl.col('match_id').n_unique()).collect().item()
    return dict(dry_run=True,network_requests=0,accepted_total=sum(counts.values()),by_platform=counts,
                timeline_sample_total=samples,workers={r:[p for p in platforms if PLATFORMS[p]==r] for r in sorted({PLATFORMS[p] for p in platforms})})


async def collect_meta(config, *, patch: str, root: Path, max_matches=1000, max_players=50,
                       matches_per_player=20, timeline_limit=None, include_diamond=False, diamond_pages=1,
                       history_days=None, target_games=None, platforms=None, dry_run=False,
                       api=None, now=None, progress=print):
    platforms=list(dict.fromkeys(platforms or [config.league.platform]))
    if not platforms or any(p not in PLATFORMS for p in platforms):raise ValueError('Unknown platform')
    if min(max_matches,max_players,matches_per_player,diamond_pages)<=0 or (timeline_limit is not None and timeline_limit<0):
        raise ValueError('Positive collection bounds required; timeline cap may be zero')
    if (history_days is not None and history_days<=0) or (target_games is not None and target_games<=0):raise ValueError('Invalid history window or target')
    patch=patch_of(patch)
    if dry_run:return inventory(root,patch,platforms)
    with writer_lock(root):
        if api is None:
            async with RiotAPI(config) as client:
                return await _collect(config,patch,root,platforms,max_matches,max_players,matches_per_player,
                    timeline_limit,include_diamond,diamond_pages,history_days,target_games,client,now,progress)
        return await _collect(config,patch,root,platforms,max_matches,max_players,matches_per_player,
            timeline_limit,include_diamond,diamond_pages,history_days,target_games,api,now,progress)


async def _collect(config,patch,root,platforms,max_matches,max_players,matches_per_player,
                   timeline_limit,include_diamond,diamond_pages,history_days,target_games,api,now,progress):
    now=now or datetime.now(timezone.utc)
    if now.tzinfo is None:raise ValueError('Collection as-of time must include timezone')
    start=now-timedelta(days=history_days or config.collector.max_history_days)
    cap=min(timeline_limit if timeline_limit is not None else config.collector.timeline_subsample_size,
            config.collector.timeline_subsample_size)
    output=root/'meta'/f'patch={patch}';manifest=output/'collection_metadata.json'
    if manifest.exists() and json.loads(manifest.read_text()).get('api_scope')!=api.scope:
        raise ValueError('Meta export belongs to another API key scope; use a separate --data-dir')
    migrate_exports(output)
    existing=inventory(root,patch,platforms)
    accepted=set()
    if existing['accepted_total']:
        accepted=set(pl.scan_parquet(str(output/'games/*.parquet')).select('match_id').unique().collect()['match_id'])
    initial=len(accepted);store=MatchStore(root,api.scope)
    db=store.db
    db.execute('''CREATE TABLE IF NOT EXISTS meta_queue (
        scope TEXT, patch TEXT, match_id TEXT, status TEXT DEFAULT 'PENDING', reason TEXT,
        sampled INTEGER DEFAULT 0, PRIMARY KEY(scope,patch,match_id))''')
    # Adopt the previous single-region queue/cache, including work interrupted before export.
    db.execute('''INSERT OR IGNORE INTO meta_queue(scope,patch,match_id)
        SELECT scope,?,match_id FROM match_ids_queue WHERE scope=?''',(patch,api.scope))
    db.executemany("UPDATE meta_queue SET status='ACCEPTED' WHERE scope=? AND patch=? AND match_id=?",
                   [(api.scope,patch,m) for m in accepted])
    exported_samples=set()
    if existing['timeline_sample_total']:
        sampled=pl.scan_parquet(str(output/'timelines/*.parquet')).select('match_id').unique().collect()['match_id']
        exported_samples=set(sampled)
        db.executemany('UPDATE meta_queue SET sampled=1 WHERE scope=? AND patch=? AND match_id=?',[(api.scope,patch,m) for m in sampled])
    db.commit()
    samples={r[0] for r in db.execute('SELECT match_id FROM meta_queue WHERE scope=? AND patch=? AND sampled=1',(api.scope,patch))}
    regions=sorted({PLATFORMS[p] for p in platforms})
    # Allocate NEW sample slots fairly across active clusters; legacy EU slots stay intact.
    remaining=max(0,cap-len(samples));new_sample_budget={r:remaining//len(regions)+(i<remaining%len(regions)) for i,r in enumerate(regions)}
    sample_used=Counter();rejects=Counter();stats={r:Counter() for r in regions}
    games=[];timelines=[];cohort_rows=[];inflight=set();attempted=set();complete=False;requests_before=api.requests

    def flush(rows,schema,directory):
        if not rows:return
        frame=frame_of(rows,schema).with_columns(pl.col('match_id').map_elements(
            lambda s:hashlib.sha256(s.encode()).hexdigest()[:2],return_dtype=pl.String).alias('_shard'))
        for (shard,),subset in frame.partition_by('_shard',as_dict=True).items():
            path=directory/f'{shard}.parquet';subset=subset.drop('_shard')
            if path.exists():subset=pl.concat([pl.read_parquet(path).select(list(schema)),subset],how='vertical')
            atomic_parquet(subset.unique(subset=['match_id','participant_id'],keep='last').sort(['match_id','participant_id']),path)
        rows.clear()

    def finished():return target_games is not None and len(accepted)>=target_games

    def report():
        return dict(schema_version=2,complete=complete,patch=patch,api_scope=api.scope,
            platforms=platforms,workers={r:dict(v) for r,v in stats.items()},rank_observed_at=now.isoformat(),
            cohort_definition='rank_at_collection_not_match',cohort_players=len(cohort_rows),
            accepted_this_run=len(accepted)-initial,accepted_total=len(accepted),target_games=target_games,
            target_reached=finished(),timeline_sample_total=len(samples),timeline_cap=cap,
            timeline_sample_this_run=sum(v['timelines'] for v in stats.values()),
            timeline_selection='persistent stable hash, new slots stratified by routing; legacy samples retained',
            rejected=dict(rejects),api_requests=api.requests-requests_before,
            discovery_history_days=history_days or config.collector.max_history_days)

    async def process(region, ids):
        for mid in sorted(set(ids),key=lambda m:hashlib.sha256(m.encode()).hexdigest()):
            if finished() or stats[region]['processed']>=max_matches:return
            if mid in accepted or mid in inflight or mid in attempted:continue
            state=db.execute('SELECT status,reason FROM meta_queue WHERE scope=? AND patch=? AND match_id=?',(api.scope,patch,mid)).fetchone()
            if state and state['status']=='REJECTED' and state['reason'] not in ('time_window','unfinished_or_future'):continue
            stats[region]['processed']+=1
            inflight.add(mid);attempted.add(mid)
            try:
                match=await api.resource(store,mid,'match')
            finally:
                inflight.discard(mid)
            if match is None:rejects['match_unavailable']+=1;continue
            # Another cluster can reach the target while this request is in flight; raw cache remains reusable.
            if finished():return
            reason=match_rejection(match,start_ms=int(start.timestamp()*1000),end_ms=int(now.timestamp()*1000),queue=config.collector.queue_id,patch=patch)
            if reason:
                rejects[reason]+=1
                db.execute("UPDATE meta_queue SET status='REJECTED',reason=? WHERE scope=? AND patch=? AND match_id=?",(reason,api.scope,patch,mid));db.commit();continue
            games.extend(flatten_match(match));accepted.add(mid);stats[region]['accepted']+=1
            # ACCEPTED is committed after export, so a killed process replays cached data safely.
            if mid in samples or (len(samples)<cap and sample_used[region]<new_sample_budget[region]):
                if mid not in samples:
                    samples.add(mid);sample_used[region]+=1
                    db.execute('UPDATE meta_queue SET sampled=1 WHERE scope=? AND patch=? AND match_id=?',(api.scope,patch,mid));db.commit()
                timeline=await api.resource(store,mid,'timeline');stats[region]['timelines']+=1
                timelines.extend(extract_timeline(match,timeline,tolerance_ms=config.collector.timeline_tolerance_ms,
                    missing_status=store.state(mid)['timeline_status'].lower()))
            if len(games)>=500:
                checkpoint()
                progress(f'Meta: {len(accepted)}/{target_games or "unbounded target"} accepted; '+', '.join(f'{r}: +{stats[r]["accepted"]}' for r in regions))

    def checkpoint():
        ids={r['match_id'] for r in games}
        flush(games,GAME_SCHEMA,output/'games');flush(timelines,TIMELINE_SCHEMA,output/'timelines')
        db.executemany("UPDATE meta_queue SET status='ACCEPTED' WHERE scope=? AND patch=? AND match_id=?",[(api.scope,patch,m) for m in ids]);db.commit()
        write_json(manifest,report())

    async def worker(region):
        for mid in (sorted(samples & accepted) if cap>0 else ()):
            if PLATFORMS[match_platform(mid)]!=region:continue
            state=store.state(mid)
            if state and state['timeline_status']=='DONE' and mid in exported_samples:continue
            match=await api.resource(store,mid,'match')
            if match is None:continue
            timeline=await api.resource(store,mid,'timeline');stats[region]['timelines']+=1
            timelines.extend(extract_timeline(match,timeline,tolerance_ms=config.collector.timeline_tolerance_ms,
                missing_status=store.state(mid)['timeline_status'].lower()))
        pending=[r[0] for r in db.execute('''SELECT q.match_id FROM meta_queue q JOIN match_ids_queue m
            ON q.scope=m.scope AND q.match_id=m.match_id WHERE q.scope=? AND q.patch=? AND m.region=?
            AND q.status!='ACCEPTED' ''',(api.scope,patch,region)) ]
        await process(region,pending)
        if finished():return
        async def seed(platform):
            if finished() or stats[region]['processed']>=max_matches:return
            cohort={}
            for tier,path in (('CHALLENGER','challengerleagues'),('GRANDMASTER','grandmasterleagues'),('MASTER','masterleagues')):
                data=await api.get(platform,f'/lol/league/v4/{path}/by-queue/RANKED_SOLO_5x5',f'league.{path}')
                if not isinstance(data,dict) or not isinstance(data.get('entries'),list):raise RiotApiError(0,f'league.{path}')
                for p in data['entries']:
                    if isinstance(p.get('puuid'),str) and p['puuid']:
                        cohort.setdefault(p['puuid'],dict(puuid=p['puuid'],tier=tier,division=p.get('rank'),lp=p.get('leaguePoints'),
                            rank_observed_at=now.isoformat(),platform=platform,region=region))
            if include_diamond:
                for page in range(1,diamond_pages+1):
                    entries=await api.get(platform,'/lol/league/v4/entries/RANKED_SOLO_5x5/DIAMOND/I','league.entries',{'page':page})
                    if not isinstance(entries,list):raise RiotApiError(0,'league.entries')
                    if not entries:break
                    for p in entries:
                        if isinstance(p.get('puuid'),str) and p['puuid']:
                            cohort.setdefault(p['puuid'],dict(puuid=p['puuid'],tier='DIAMOND',division='I',lp=p.get('leaguePoints'),
                                rank_observed_at=now.isoformat(),platform=platform,region=region))
            if not cohort:raise ValueError('LEAGUE-V4 returned no PUUID cohort on '+platform)
            selected=sorted(cohort,key=lambda p:hashlib.sha256(p.encode()).hexdigest())[:max_players]
            current=pl.DataFrame([cohort[p] for p in selected]);cohort_rows.extend(current.to_dicts())
            atomic_parquet(current,output/'cohorts'/f'{int(now.timestamp()*1000)}-{platform}.parquet')
            cohort_file=output/'cohort.parquet'
            if cohort_file.exists():current=pl.concat([pl.read_parquet(cohort_file),current],how='diagonal_relaxed')
            atomic_parquet(current.unique('puuid',keep='first'),cohort_file)
            discovered=set()
            for i,puuid in enumerate(selected,1):
                if finished():return
                ids=await api.match_ids(puuid,start_time=int(start.timestamp()),end_time=int(now.timestamp()),limit=matches_per_player,routing=region)
                for mid in ids:
                    actual=PLATFORMS[match_platform(mid)]
                    if actual!=region:continue
                    store.enqueue(mid,actual)
                    db.execute('INSERT OR IGNORE INTO meta_queue(scope,patch,match_id) VALUES(?,?,?)',(api.scope,patch,mid))
                    if mid not in accepted:discovered.add(mid)
                db.commit();stats[region]['listed_players']+=1
                if i%25==0:progress(f'{platform}: listed {i}/{len(selected)} players, {len(discovered)} candidate IDs.')
                # Bounded chunks overlap discovery/download work and persist progress early.
                if len(discovered)>=500 or i==len(selected):
                    await process(region,discovered);discovered.clear()
                    if finished() or stats[region]['processed']>=max_matches:return

        children=[asyncio.create_task(seed(p)) for p in platforms if PLATFORMS[p]==region]
        try:
            await asyncio.gather(*children)
        finally:
            for task in children:
                if not task.done():task.cancel()
            await asyncio.gather(*children,return_exceptions=True)

    tasks=[]
    try:
        write_json(manifest,report())
        tasks=[asyncio.create_task(worker(r),name='collector-'+r) for r in regions]
        await asyncio.gather(*tasks)
        complete=True
    finally:
        for task in tasks:
            if not task.done():task.cancel()
        if tasks:await asyncio.gather(*tasks,return_exceptions=True)
        try:checkpoint()
        finally:store.close()
    return report()

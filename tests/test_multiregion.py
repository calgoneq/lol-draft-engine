"""Network is blocked by conftest; transports and time are controlled here."""
import asyncio
from dataclasses import replace
import hashlib
import json
import sqlite3

import httpx
import numpy as np
import polars as pl
import pytest

from src.collector.meta import collect_meta, migrate_exports, writer_lock
from src.collector.riot_api import RiotAPI
from src.collector.rate_limiter import RateLimiter
from src.collector.storage import MatchStore
from src.common.config import AppConfig, EngineSettings
from src.common.regions import PLATFORMS
from src.common.types import DraftAction
from src.etl.features import flatten_match, frame_of, GAME_SCHEMA
from src.etl.build_matrices import build_matrices, temporal_split
from src.ml.dataset import load_examples
from src.ml.calibrate_weights import train_weights, chronological_oof_logits
from tests.test_phase2_history import match, timeline, NOW, Clock
from tests.test_phase2_etl import dataset
from tests.test_phase3_engine import draft, wildcard_sim
from tests.test_phase5 import synthetic_examples
from tests.test_dashboard import render_text
from src.tui.dashboard import Dashboard
from src.lcu.connector import LcuSnapshot


def config():return AppConfig(riot_api_key='test',league={'platform':'eun1','routing':'europe'})


async def test_routing_workers_are_parallel_and_eu_shares_regional_limiter(tmp_path):
    calls=[];active=set();seen_parallel=False
    async def handler(req):
        nonlocal seen_parallel
        host=req.url.host.split('.')[0];path=req.url.path;calls.append((host,path))
        active.add(host)
        await asyncio.sleep(0)
        if {'europe','americas','asia'}<=active:seen_parallel=True
        if '/league/' in path:return httpx.Response(200,json={'entries':[{'puuid':host}]})
        if path.endswith('/ids'):
            seed=path.split('/by-puuid/')[1].split('/')[0]
            # Both European seed lists discover the same two matches.
            mids=['EUN1_1','EUW1_1'] if host=='europe' else ['NA1_1'] if host=='americas' else ['KR_1']
            assert PLATFORMS[seed]==host
            return httpx.Response(200,json=mids)
        mid=path.split('/matches/')[1].split('/')[0]
        assert PLATFORMS[mid.split('_')[0].lower()]==host
        return httpx.Response(200,json=timeline(mid) if path.endswith('/timeline') else match(mid))
    clock=Clock()
    async with RiotAPI(config(),transport=httpx.MockTransport(handler),limiter_factory=lambda:RateLimiter(clock=clock,sleep=clock.sleep)) as api:
        report=await collect_meta(config(),patch='16.22',root=tmp_path,platforms=['eun1','euw1','na1','kr'],
            max_players=1,max_matches=10,timeline_limit=3,target_games=4,api=api,now=NOW)
        assert len({id(api.limiters[r]) for r in ('europe','americas','asia')})==3
        regional_calls=[(h,p) for h,p in calls if '/matches/' in p and not p.endswith(('/ids','/timeline'))]
        assert len(regional_calls)==4
        before=len(calls)
        repeated=await collect_meta(config(),patch='16.22',root=tmp_path,platforms=['eun1','euw1','na1','kr'],
            max_players=1,max_matches=10,timeline_limit=3,target_games=4,api=api,now=NOW)
        assert len(calls)==before and repeated['accepted_this_run']==0
    assert seen_parallel and report['accepted_total']==4 and report['timeline_sample_total']<=3
    games=pl.read_parquet(tmp_path/'meta/patch=16.22/games/*.parquet')
    assert games.height==40 and games.unique(['match_id','participant_id']).height==40
    assert set(games['platform'])=={'eun1','euw1','na1','kr'}
    db=sqlite3.connect(tmp_path/'collector.sqlite')
    assert set(db.execute('SELECT platform,region FROM match_ids_queue'))==set((p,PLATFORMS[p]) for p in ('eun1','euw1','na1','kr'))
    db.close()


async def test_europe_429_does_not_block_asia_or_americas():
    blocked=asyncio.Event();release=asyncio.Event();clock=[0.];eu_calls=0
    async def sleep(delay):blocked.set();await release.wait();clock[0]+=delay
    async def handler(req):
        nonlocal eu_calls
        if req.url.host.startswith('europe'):
            eu_calls+=1
            if eu_calls==1:return httpx.Response(429,headers={'Retry-After':'120'})
        return httpx.Response(200,json=[])
    async with RiotAPI(config(),transport=httpx.MockTransport(handler),
            limiter_factory=lambda:RateLimiter(clock=lambda:clock[0],sleep=sleep)) as api:
        european=asyncio.create_task(api.match_ids('eun1',start_time=0,end_time=100,limit=1,routing='europe'))
        await blocked.wait()
        second=asyncio.create_task(api.match_ids('euw1',start_time=0,end_time=100,limit=1,routing='europe'))
        for region in ('americas','asia'):
            assert await api.match_ids('p',start_time=0,end_time=100,limit=1,routing=region)==[]
        assert not european.done() and not second.done() and eu_calls==1
        release.set();await asyncio.gather(european,second)
        assert eu_calls==3


def test_legacy_sqlite_and_parquet_migration_preserves_all_values(tmp_path):
    db=sqlite3.connect(tmp_path/'collector.sqlite')
    db.execute('''CREATE TABLE match_ids_queue(scope TEXT, match_id TEXT,region TEXT,discovered_at REAL,
        match_status TEXT DEFAULT 'PENDING',timeline_status TEXT DEFAULT 'PENDING',match_attempts INTEGER DEFAULT 0,
        timeline_attempts INTEGER DEFAULT 0,match_next_retry REAL DEFAULT 0,timeline_next_retry REAL DEFAULT 0,
        match_error TEXT,timeline_error TEXT,PRIMARY KEY(scope,match_id))''')
    db.execute("INSERT INTO match_ids_queue(scope,match_id,region,discovered_at) VALUES('s','EUN1_1','europe',0)");db.commit();db.close()
    store=MatchStore(tmp_path,'s')
    assert store.state('EUN1_1')['platform']=='eun1';store.close()
    output=tmp_path/'meta/patch=16.22';path=output/'games/00.parquet';path.parent.mkdir(parents=True)
    legacy=frame_of(flatten_match(match()),GAME_SCHEMA).drop('region','platform');legacy.write_parquet(path)
    assert migrate_exports(output)==1
    after=pl.read_parquet(path)
    assert after.select(legacy.columns).equals(legacy) and after['region'].unique().to_list()==['europe']
    assert migrate_exports(output)==0


async def test_offline_dry_run_needs_no_api_key_and_does_not_write(tmp_path,monkeypatch):
    from src.collector import meta
    monkeypatch.setattr(meta,'RiotAPI',lambda *a,**kw:pytest.fail('API created during dry run'))
    report=await collect_meta(AppConfig(),patch='16.22',root=tmp_path,platforms=['eun1','euw1','na1','kr'],dry_run=True)
    assert report['network_requests']==0 and report['workers']['europe']==['eun1','euw1']
    assert not list(tmp_path.iterdir())


def test_writer_lock_prevents_two_meta_writers(tmp_path):
    with writer_lock(tmp_path):
        with pytest.raises(ValueError,match='Another meta collector'):
            with writer_lock(tmp_path):pass
    with writer_lock(tmp_path):pass


async def test_cancelled_selected_timeline_is_repaired_without_duplicate_match(tmp_path):
    fail=True;details=0
    async def handler(req):
        nonlocal fail,details
        path=req.url.path
        if '/league/' in path:return httpx.Response(200,json={'entries':[{'puuid':'p'}]})
        if path.endswith('/ids'):return httpx.Response(200,json=['EUN1_1'])
        if path.endswith('/timeline'):
            if fail:raise asyncio.CancelledError()
            return httpx.Response(200,json=timeline())
        details+=1;return httpx.Response(200,json=match())
    async with RiotAPI(config(),transport=httpx.MockTransport(handler)) as api:
        with pytest.raises(asyncio.CancelledError):
            await collect_meta(config(),patch='16.22',root=tmp_path,max_players=1,target_games=1,timeline_limit=1,api=api,now=NOW)
        fail=False
        report=await collect_meta(config(),patch='16.22',root=tmp_path,max_players=1,target_games=1,timeline_limit=1,api=api,now=NOW)
    assert details==1 and report['accepted_total']==1
    assert pl.read_parquet(tmp_path/'meta/patch=16.22/timelines/*.parquet')['timeline_status'].unique().to_list()==['available']


def test_regional_etl_keeps_eu_popularity_and_side_but_pools_pairs(tmp_path):
    games,_=dataset(tmp_path)
    kr=games.with_columns(pl.col('match_id').str.replace('EUN1','KR'),pl.lit(False).alias('unused')).drop('unused')
    # KR has different champion identities and winning side; EU observables must be unaffected.
    kr=kr.with_columns((pl.col('champion_id')+20).alias('champion_id'),(pl.col('team_id')==100).alias('win'))
    mixed=pl.concat([games,kr]);mixed.write_parquet(tmp_path/'mixed.parquet')
    eu=build_matrices(tmp_path/'games.parquet',tmp_path/'eu',patch='16.22')
    meta=build_matrices(tmp_path/'mixed.parquet',tmp_path/'mixed',patch='16.22')
    assert meta['region_policy']['priority_platforms']==['eun1'] and meta['side_bias_logit']==eu['side_bias_logit']
    with np.load(tmp_path/'mixed/engine_cache.npz') as a:
        korea=a['champion_ids']>20
        assert a['games'][korea].sum()>0 and a['popularity_games'][korea].sum()==0
        assert a['opponent_n'].sum()>0
    later=pl.read_parquet(tmp_path/'mixed/evaluation_features.parquet')
    assert set(later['region'])=={'europe','asia'}


def test_fresh_test_floor_and_evaluated_artifacts_are_protected(tmp_path):
    games,_=dataset(tmp_path);floor=games['game_start_ms'].max()-2*3600000
    split,meta=temporal_split(games.lazy(),test_not_before_ms=floor)
    assert split.filter(pl.col('split')=='test')['game_start_ms'].min()>=floor
    with pytest.raises(ValueError,match='empty'):
        temporal_split(games.lazy(),test_not_before_ms=games['game_end_ms'].max()+1)
    output=tmp_path/'artifact';(output/'phase5').mkdir(parents=True);(output/'phase5/report.json').write_text('{}')
    with pytest.raises(ValueError,match='immutable'):build_matrices(tmp_path/'games.parquet',output,patch='16.22')


def test_regional_training_weights_and_eu_calibration_do_not_use_kr_cal_labels():
    train=synthetic_examples(800);cal=synthetic_examples(200)
    train=replace(train,platforms=np.array(['eun1','kr']*400),sample_weight=np.array([1.,.35]*400))
    cal=replace(cal,platforms=np.array(['eun1','kr']*100))
    before=train_weights(train,cal)
    y=cal.y.copy();y[cal.platforms=='kr']=1-y[cal.platforms=='kr']
    assert train_weights(train,replace(cal,y=y))==before
    initial,folds=chronological_oof_logits(train)
    assert np.isfinite(initial).sum()>0 and all(f['calibration_end_ms']<f['prediction_start_ms'] for f in folds)


def test_ban_panel_stays_open_between_ban_actions_and_closes_after_skipped_bans():
    state=draft();state.phase='BAN_PICK'
    state.actions=[[DraftAction(id=1,actor_cell_id=0,champion_id=0,type='ban',is_in_progress=False,completed=False)]]
    assert state.bans_open
    d=Dashboard(wildcard_sim(),{'1':'Ashe'});d.consume(LcuSnapshot('ok','ChampSelect',state))
    assert 'Bany 0/10' in render_text(d)
    state.actions[0][0].completed=True
    assert not state.bans_open
    state.phase='FINALIZATION';state.actions[0][0].completed=False
    assert not state.bans_open


def test_xayah_only_pool_uses_advantage_gate_until_unavailable_and_then_top5():
    s=wildcard_sim();s.pool.pool=[p for p in s.pool.pool if p.champion_id==498]
    for cid in (4,5,6):s.data.difficulty[s.data.node(cid,3)]=3
    s=type(s)(s.model,s.pool,EngineSettings(wildcard_min_pool_options=1,wildcard_min_p_win_gain=1,wildcard_depleted_options=5))
    state=draft();result=s.analyze(state)
    assert not result['wildcard']['top_picks'] and result['wildcard']['pool_options']==1
    state.my_bans=[498];result=s.analyze(state)
    assert result['wildcard']['reason']=='pool_depleted' and len(result['wildcard']['top_picks'])==5
    assert all(p['champion_id'] not in (498,222,145) for p in result['wildcard']['top_picks'])


def test_top_k_materialization_keeps_exact_rank_and_scores():
    s=wildcard_sim();state=draft();own,enemy=s._prepare(state)[0]
    candidates=s._available(state,2)
    all_rows=s._rank(state,own,enemy,2,0,candidates,1,3)
    limited=s._rank(state,own,enemy,2,0,candidates,1,3,top_k=3)
    assert limited==all_rows[:3]


def test_regional_pipeline_reports_eu_gate_and_platform_weights(tmp_path):
    from src.ml.pipeline import train_phase5
    from src.engine.loaders import load_engine
    games,_=dataset(tmp_path)
    kr=games.with_columns(pl.col('match_id').str.replace('EUN1','KR'))
    pl.concat([games,kr]).write_parquet(tmp_path/'mixed.parquet')
    output=tmp_path/'artifact';build_matrices(tmp_path/'mixed.parquet',output,patch='16.22')
    cfg=config();model=load_engine(output,cfg,include_personal=False,enable_phase5=False)
    examples=load_examples(model,output,'weight_train',regional_settings=cfg.ml)
    assert set(examples.platforms)=={'eun1','kr'}
    assert np.all(examples.sample_weight[examples.platforms=='kr']==.35)
    assert np.all(examples.sample_weight[examples.platforms=='eun1']==1.)
    report=train_phase5(output,cfg)
    assert report['actual_samples']['test']['n']==8
    assert report['deployment_gate_n']==4 and report['deployment_region']=='EU'
    assert set(report['regional_metrics'])=={'eun1','kr'}
    assert not report['engine_accepted'] and not report['ml_accepted']


def test_future_regional_weights_do_not_change_earlier_oof_predictions():
    data=synthetic_examples(800)
    data=replace(data,platforms=np.array(['eun1','kr']*400),sample_weight=np.array([1.,.35]*400))
    initial,_=chronological_oof_logits(data)
    changed=data.sample_weight.copy();changed[600:]=20
    result,_=chronological_oof_logits(replace(data,sample_weight=changed))
    np.testing.assert_allclose(initial[:600],result[:600],equal_nan=True)

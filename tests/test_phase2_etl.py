from copy import deepcopy
from pathlib import Path

import httpx
import numpy as np
import polars as pl
import pytest

from src.collector.riot_api import RiotAPI, collect_meta
from src.common.config import AppConfig
from src.etl.build_matrices import build_matrices, prior_experience, temporal_split
from src.etl.features import GAME_SCHEMA, TIMELINE_SCHEMA, extract_timeline, flatten_match, frame_of
from tests.test_phase2_history import match, timeline, START, NOW


def dataset(tmp_path):
    rows=[]; tf=[]
    for i in range(40):
        mid=f'EUN1_{i+1}'; data=match(mid,START-(40-i)*3600000)
        # Vary outcomes; keep both complete teams. Same players repeat for OTP history.
        if i%3:
            for p in data['info']['participants']: p['win']=not p['win']
        rows.extend(flatten_match(data));tf.extend(extract_timeline(data,timeline(mid)))
    games=frame_of(rows,GAME_SCHEMA);timelines=frame_of(tf,TIMELINE_SCHEMA)
    games.write_parquet(tmp_path/'games.parquet');timelines.write_parquet(tmp_path/'timelines.parquet')
    return games,timelines


def test_build_shapes_splits_and_future_mutation_cannot_change_training(tmp_path):
    games,timelines=dataset(tmp_path)
    output=tmp_path/'artifacts'
    metadata=build_matrices(tmp_path/'games.parquet',output,patch='16.22',timelines_path=tmp_path/'timelines.parquet')
    assert metadata['split']['counts']=={'matrix_train':24,'weight_train':8,'calibration':4,'test':4}
    with np.load(output/'engine_cache.npz',allow_pickle=False) as loaded:
        before={k:loaded[k].copy() for k in loaded.files}
    assert before['games'].shape==(10,5)
    assert before['opponent_n'].shape==(50,50)
    assert np.allclose(before['opponent_delta'], -before['opponent_delta'].T)
    assert np.allclose(before['ally_delta'],before['ally_delta'].T)
    assert before['gd15_mean'][0,0]==500
    assert before['gd15_expected'][0,0]==pytest.approx(500*24/(24+20))
    assert np.isnan(before['gd15_expected'][0,1])  # Missing role/timeline is still unknown, not zero.
    assert metadata['side_blue_games']==24
    assert metadata['side_blue_posterior_wr']==pytest.approx((metadata['side_blue_wins']+10000)/(24+20000))
    assert abs(metadata['side_bias_logit'])<abs(metadata['side_bias_raw_logit'])
    assert before['games'].sum()==240
    cutoff=metadata['training_cutoff_ms']
    games.with_columns(pl.when(pl.col('game_start_ms')>=cutoff).then(~pl.col('win')).otherwise(pl.col('win')).alias('win'),
        pl.when(pl.col('game_start_ms')>=cutoff).then(999).otherwise(pl.col('damage_ad_share')).alias('damage_ad_share')).write_parquet(tmp_path/'games.parquet')
    later_ids=games.filter(pl.col('game_start_ms')>=cutoff)['match_id'].unique().to_list()
    timelines.with_columns(pl.when(pl.col('match_id').is_in(later_ids)).then(99999)
                           .otherwise(pl.col('gd_15')).alias('gd_15')).write_parquet(tmp_path/'timelines.parquet')
    build_matrices(tmp_path/'games.parquet',output,patch='16.22',timelines_path=tmp_path/'timelines.parquet')
    with np.load(output/'engine_cache.npz',allow_pickle=False) as after:
        for key in before:
            if before[key].dtype.kind in 'US': np.testing.assert_array_equal(before[key],after[key])
            else: np.testing.assert_allclose(before[key],after[key],equal_nan=True)
    evaluation=pl.read_parquet(output/'evaluation_features.parquet')
    expected=evaluation.filter((pl.col('champion_id')==1)&(pl.col('role')=='TOP'))['expected_gd15']
    assert expected[0]==pytest.approx(before['gd15_expected'][0,0])
    assert 'duration_s' not in evaluation.columns and 'gd_15' not in evaluation.columns
    assert set(evaluation['split'])=={'weight_train','calibration','test'}


def test_runtime_loads_shrunk_gd_once_and_same_side_posterior(tmp_path):
    from src.engine.loaders import load_engine
    from src.engine.math_model import sigmoid
    dataset(tmp_path)
    output=tmp_path/'artifacts'
    metadata=build_matrices(tmp_path/'games.parquet',output,patch='16.22',timelines_path=tmp_path/'timelines.parquet')
    model=load_engine(output,AppConfig(),raw_root=tmp_path/'empty',as_of_ms=int(NOW.timestamp()*1000))
    node=model.data.node(1,0)
    assert model.data.gd15[node]==pytest.approx(500*24/44)
    assert model.data.gd15_n[node]==24
    assert sigmoid(model.score_batch([0]*5,[0]*5,side=1)[0])==pytest.approx(metadata['side_blue_posterior_wr'])


def test_experience_uses_completed_earlier_games_not_current_or_future(tmp_path):
    games,_=dataset(tmp_path)
    rows=prior_experience(games.lazy()).collect().filter(pl.col('puuid')=='p0').sort('game_start_ms')
    assert rows['prior_games'].to_list()==list(range(40))
    changed=games.with_columns((pl.col('game_end_ms')+7200000).alias('game_end_ms'))
    rows=prior_experience(changed.lazy()).collect().filter(pl.col('puuid')=='p0').sort('game_start_ms')
    assert rows['prior_games'].head(3).to_list()==[0,0,0]


def test_temporal_split_keeps_same_match_and_start_times_together_and_purges_overlap(tmp_path):
    games,_=dataset(tmp_path)
    cutoff=sorted(set(games['game_start_ms']))[24]
    games=games.with_columns(pl.when(pl.col('match_id')=='EUN1_24').then(cutoff+1000).otherwise(pl.col('game_end_ms')).alias('game_end_ms'))
    splits,meta=temporal_split(games.lazy())
    assert splits.filter(pl.col('match_id')=='EUN1_24')['purged_overlap'].item()
    assert meta['counts']['matrix_train']==23
    with pytest.raises(ValueError,match='10 distinct'): temporal_split(games.head(50).lazy())


async def test_meta_cohort_uses_puuid_deduplicates_and_filters_patch(tmp_path):
    calls=[]
    def handler(req):
        calls.append(req.url.path)
        if '/league/' in req.url.path: return httpx.Response(200,json={'entries':[{'puuid':'p0','leaguePoints':100}]})
        if req.url.path.endswith('/ids'): return httpx.Response(200,json=['EUN1_1','EUN1_2','EUN1_3'])
        if req.url.path.endswith('/timeline'): return httpx.Response(200,json=timeline())
        if req.url.path.endswith('_2'): return httpx.Response(200,json=match('EUN1_2',duration=200))
        if req.url.path.endswith('_3'):
            data=match('EUN1_3');data['info']['gameVersion']='16.21.1';return httpx.Response(200,json=data)
        return httpx.Response(200,json=match())
    cfg=AppConfig(riot_api_key='test',league={'platform':'eun1','routing':'europe'})
    async with RiotAPI(cfg,transport=httpx.MockTransport(handler)) as api:
        report=await collect_meta(cfg,patch='16.22',root=tmp_path,max_matches=3,max_players=1,matches_per_player=3,timeline_limit=1,api=api,now=NOW)
        assert report['accepted_this_run']==1 and report['rejected']=={'remake':1,'patch':1}
        await collect_meta(cfg,patch='16.22',root=tmp_path,max_matches=3,max_players=1,matches_per_player=3,timeline_limit=1,api=api,now=NOW)
    assert all('summoner' not in p for p in calls)
    assert pl.scan_parquet(str(tmp_path/'meta/patch=16.22/games/*.parquet')).collect().height==10


async def test_timeline_sample_cap_persists_across_meta_runs(tmp_path):
    current=1;timeline_calls=[]
    def handler(req):
        if '/league/' in req.url.path:return httpx.Response(200,json={'entries':[{'puuid':'p0','leaguePoints':100}]})
        if req.url.path.endswith('/ids'):return httpx.Response(200,json=[f'EUN1_{current}'])
        if req.url.path.endswith('/timeline'):
            timeline_calls.append(req.url.path);return httpx.Response(200,json=timeline(f'EUN1_{current}'))
        return httpx.Response(200,json=match(f'EUN1_{current}'))
    cfg=AppConfig(riot_api_key='test')
    async with RiotAPI(cfg,transport=httpx.MockTransport(handler)) as api:
        for current in (1,2):
            report=await collect_meta(cfg,patch='16.22',root=tmp_path,max_matches=1,max_players=1,matches_per_player=1,timeline_limit=1,api=api,now=NOW)
    assert len(timeline_calls)==1 and report['timeline_sample_total']==1
    assert pl.scan_parquet(str(tmp_path/'meta/patch=16.22/games/*.parquet')).collect().height==20


async def test_night_collection_target_diamond_pages_and_cancel_resume(tmp_path):
    import asyncio
    from src.collector.storage import MatchStore
    pages=[]; fail=True
    async def handler(req):
        nonlocal fail
        path=req.url.path
        if '/entries/' in path:
            pages.append(int(req.url.params['page']))
            return httpx.Response(200,json=[{'puuid':'p1','leaguePoints':40}] if pages[-1]==1 else [])
        if '/league/' in path:return httpx.Response(200,json={'entries':[{'puuid':'p0','leaguePoints':100}]})
        if path.endswith('/ids'):return httpx.Response(200,json=['EUN1_1','EUN1_2','EUN1_3'])
        if fail:
            fail=False
            return httpx.Response(200,json=match('EUN1_'+path.split('_')[-1]))
        raise asyncio.CancelledError()
    cfg=AppConfig(riot_api_key='test')
    async with RiotAPI(cfg,transport=httpx.MockTransport(handler)) as api:
        with pytest.raises(asyncio.CancelledError):
            await collect_meta(cfg,patch='16.22',root=tmp_path,max_matches=3,max_players=1,matches_per_player=3,
                timeline_limit=0,include_diamond=True,diamond_pages=3,history_days=14,target_games=2,api=api,now=NOW)
    assert pages==[1,2]
    assert pl.scan_parquet(str(tmp_path/'meta/patch=16.22/games/*.parquet')).collect().height==10
    store=MatchStore(tmp_path,api.scope)
    assert store.db.execute('SELECT COUNT(*) FROM match_ids_queue').fetchone()[0]==3
    store.close()

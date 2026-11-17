from datetime import datetime, timezone
import json

import httpx
import polars as pl
import pytest

from src.collector.my_history import collect_history
from src.collector.rate_limiter import RateLimiter
from src.collector.riot_api import RiotAPI, RiotApiError
from src.common.config import AppConfig
from src.common.metadata import PlayerPool
from src.etl.features import extract_timeline, match_rejection

NOW = datetime(2026,11,15,tzinfo=timezone.utc)
START = int(NOW.timestamp()*1000)-3600000


def match(mid='EUN1_1', start=START, duration=1800):
    roles = ['TOP','JUNGLE','MIDDLE','BOTTOM','UTILITY']
    return {'metadata':{'matchId':mid},'info':{'queueId':420,'mapId':11,'gameStartTimestamp':start,
        'gameEndTimestamp':start+duration*1000,'gameDuration':duration,'gameVersion':'16.22.123.456',
        'participants':[{'participantId':i+1,'puuid':f'p{i}','championId':i+1,'teamId':100 if i<5 else 200,
            'teamPosition':roles[i%5],'win':i<5,'totalMinionsKilled':100,'neutralMinionsKilled':20,
            'physicalDamageDealtToChampions':300,'magicDamageDealtToChampions':500,'trueDamageDealtToChampions':200,
            'totalDamageTaken':10000,'damageSelfMitigated':5000,'challenges':{'enemyChampionImmobilizations':10}}
            for i in range(10)]}}


def timeline(mid='EUN1_1'):
    return {'metadata':{'matchId':mid},'info':{'frames':[{'timestamp':t,'participantFrames':{
        str(i+1):{'minionsKilled':100,'jungleMinionsKilled':5,'totalGold':6000-i*100,'currentGold':5,
                  'xp':5000-i*10} for i in range(10)}} for t in (600100,900367)]}}


class Clock:
    def __init__(self): self.now=1000; self.waits=[]
    def __call__(self): return self.now
    async def sleep(self, delay): self.waits.append(delay); self.now+=delay


def test_timeline_uses_total_gold_cs_and_actual_timestamp():
    row = extract_timeline(match(),timeline())[0]
    assert row['cs_15']==105 and row['gd_15']==500 and row['xpd_15']==50
    assert row['snapshot_ms_15']==900367 and row['offset_ms_15']==367
    assert row['opponent_participant_id']==6
    assert extract_timeline(match(duration=800),timeline())[0]['cs_15'] is None
    assert extract_timeline(match(),timeline(),tolerance_ms=200)[0]['gd_15'] is None
    assert extract_timeline(match(),None)[0]['gd_15'] is None


async def test_limiter_application_method_headers_and_retry_after():
    clock=Clock(); limiter=RateLimiter(clock=clock,sleep=clock.sleep,utilization=1)
    async with limiter.slot('match'):
        limiter.observe('match',{'X-App-Rate-Limit':'20:1,100:120','X-App-Rate-Limit-Count':'20:1,99:120',
                                 'X-Method-Rate-Limit':'1:10','X-Method-Rate-Limit-Count':'1:10'},200)
    async with limiter.slot('match'): pass
    assert 10 <= clock.waits[-1] < 11
    async with limiter.slot('other'): pass
    assert clock.now >= 1120  # All methods share the application budget.
    limiter.observe('match',{'Retry-After':'150'},429)
    assert not limiter.ready.is_set()
    before=clock.now
    async with limiter.slot('other'): pass
    assert clock.now >= before+150 and limiter.ready.is_set()


async def test_private_pipeline_retries_and_cache_without_network(tmp_path):
    calls=[]; timeline_attempt=0
    def handler(req):
        nonlocal timeline_attempt
        calls.append(req)
        assert req.headers['X-Riot-Token']=='test-key'
        if '/accounts/' in req.url.path: return httpx.Response(200,json={'puuid':'p0'})
        if req.url.path.endswith('/ids'): return httpx.Response(200,json=['EUN1_1','EUN1_2'])
        if req.url.path.endswith('/timeline'):
            timeline_attempt+=1
            if timeline_attempt==1: return httpx.Response(503)
            return httpx.Response(200,json=timeline())
        return httpx.Response(200,json=match() if req.url.path.endswith('_1') else match('EUN1_2',duration=200))
    cfg=AppConfig(riot_api_key='test-key'); clock=Clock()
    pool=PlayerPool(game_name='name space',tag_line='TAG',puuid='stale',pool=[])
    async with RiotAPI(cfg,transport=httpx.MockTransport(handler),sleep=clock.sleep,
                       limiter_factory=lambda:RateLimiter(clock=clock,sleep=clock.sleep)) as api:
        report=await collect_history(cfg,pool,api=api,root=tmp_path,now=NOW,progress=lambda _:None)
        assert report['games']==1 and report['rejected']=={'remake':1}
        count=len(calls)
        await collect_history(cfg,pool,api=api,root=tmp_path,now=NOW,progress=lambda _:None)
        assert len(calls)==count+2  # Resolve identity and list; all details/timeline cached.
    games=pl.read_parquet(tmp_path/'private/my_games.parquet')
    tf=pl.read_parquet(tmp_path/'private/my_timeline_features.parquet')
    assert games['puuid'].to_list()==['p0'] and tf['gd_15'].to_list()==[500]
    assert any('startTime=' in str(r.url) and 'queue=420' in str(r.url) for r in calls)


async def test_hosts_are_isolated_and_auth_failure_is_not_retried():
    calls=[]
    def handler(req):
        calls.append(req.url.host)
        return httpx.Response(403)
    async with RiotAPI(AppConfig(riot_api_key='SECRET'),transport=httpx.MockTransport(handler)) as api:
        for host in ('eun1','europe'):
            with pytest.raises(RiotApiError) as error: await api.get(host,'/lol/test','test')
            assert 'SECRET' not in str(error.value)
        assert api.limiters['eun1'] is not api.limiters['europe']
    assert len(calls)==2


def test_timeline_ambiguous_roles_partial_fields_and_wrong_match_are_null():
    data=match();data['info']['participants'][5]['teamPosition']=''
    row=extract_timeline(data,timeline())[0]
    assert row['gd_15'] is None and 'ambiguous_role' in row['quality_flags']
    broken=timeline();broken['info']['frames'][1]['participantFrames']['1']=None
    row=extract_timeline(match(),broken)[0]
    assert row['cs_15'] is None and row['gd_15'] is None
    assert 'incomplete_frame_15' in row['quality_flags']
    assert extract_timeline(match(),timeline('EUN1_999'))[0]['timeline_status']=='invalid'


@pytest.mark.parametrize('change, reason', [
    ({'queueId':440},'queue_or_map'),({'mapId':12},'queue_or_map'),
    ({'gameStartTimestamp':START-10000000000},'time_window'),
    ({'gameEndTimestamp':int(NOW.timestamp()*1000)+1000},'unfinished_or_future'),
    ({'gameVersion':'16.21.4'},'patch'),({'gameDuration':299},'remake'),
    ({'participants':[]},'incomplete_participants'),
])
def test_qualification_filters(change,reason):
    data=match();data['info'].update(change)
    assert match_rejection(data,start_ms=START-1000,end_ms=int(NOW.timestamp()*1000),patch='16.22')==reason


async def test_timeline_404_does_not_remove_match_and_is_retried_later(tmp_path,monkeypatch):
    from src.collector.storage import MatchStore
    from src.collector import storage
    clock=Clock(); calls=[]; available=False
    def handler(req):
        calls.append(req.url.path)
        if req.url.path.endswith('/timeline'):
            return httpx.Response(200,json=timeline()) if available else httpx.Response(404)
        return httpx.Response(200,json=match())
    monkeypatch.setattr(storage.time,'time',clock)
    store=MatchStore(tmp_path,'test')
    try:
        async with RiotAPI(AppConfig(riot_api_key='test'),transport=httpx.MockTransport(handler)) as api:
            assert await api.resource(store,'EUN1_1','match')
            assert await api.resource(store,'EUN1_1','timeline') is None
            assert store.state('EUN1_1')['match_status']=='DONE'
            assert store.state('EUN1_1')['timeline_status']=='MISSING'
            available=True
            assert await api.resource(store,'EUN1_1','timeline') is None
            assert len(calls)==2
            clock.now+=3601
            assert await api.resource(store,'EUN1_1','timeline')
            assert store.state('EUN1_1')['timeline_status']=='DONE'
    finally: store.close()


async def test_real_429_retry_blocks_host_and_never_follows_redirects():
    clock=Clock();calls=[]
    def handler(req):
        calls.append((clock.now,req.url.host))
        if len(calls)==1:return httpx.Response(429,headers={'Retry-After':'121'})
        return httpx.Response(200,json={})
    async with RiotAPI(AppConfig(riot_api_key='test'),transport=httpx.MockTransport(handler),sleep=clock.sleep,
                       limiter_factory=lambda:RateLimiter(clock=clock,sleep=clock.sleep)) as api:
        assert await api.get('europe','/lol/test','test')=={}
    assert calls[1][0]-calls[0][0]>=121
    async with RiotAPI(AppConfig(riot_api_key='test'),transport=httpx.MockTransport(lambda r:httpx.Response(302,headers={'Location':'https://example.com'}))) as api:
        with pytest.raises(RiotApiError) as error:await api.get('europe','/lol/test','test')
        assert error.value.status==302 and api.requests==1


async def test_matchlist_pagination_pins_time_window_and_deduplicates():
    params=[]
    def handler(req):
        params.append(dict(req.url.params))
        return httpx.Response(200,json=[f'EUN1_{i}' for i in (range(100) if len(params)==1 else range(99,104))])
    async with RiotAPI(AppConfig(riot_api_key='test'),transport=httpx.MockTransport(handler)) as api:
        ids=await api.match_ids('p',start_time=100,end_time=200,limit=105)
    assert len(ids)==104 and len(set(ids))==104
    assert params[0]['startTime']=='100' and params[0]['endTime']=='200'
    assert params[1]['start']=='100' and params[1]['count']=='5'


async def test_empty_history_writes_typed_empty_exports(tmp_path):
    def handler(req):
        return httpx.Response(200,json={'puuid':'p0'} if '/accounts/' in req.url.path else [])
    cfg=AppConfig(riot_api_key='test')
    async with RiotAPI(cfg,transport=httpx.MockTransport(handler)) as api:
        result=await collect_history(cfg,PlayerPool(game_name='n',tag_line='t',pool=[]),api=api,root=tmp_path,now=NOW,progress=lambda _:None)
    assert result['games']==0
    assert pl.read_parquet(tmp_path/'private/my_timeline_features.parquet').schema['gd_15']==pl.Int64


async def test_concurrent_same_resource_is_fetched_once(tmp_path):
    import asyncio
    from src.collector.storage import MatchStore
    calls=[]
    async def handler(req):
        calls.append(req)
        await asyncio.sleep(0)
        return httpx.Response(200,json=match())
    store=MatchStore(tmp_path,'scope')
    try:
        async with RiotAPI(AppConfig(riot_api_key='test'),transport=httpx.MockTransport(handler)) as api:
            rows=await asyncio.gather(*(api.resource(store,'EUN1_1','match') for _ in range(5)))
        assert len(calls)==1 and len(rows)==5
    finally:store.close()

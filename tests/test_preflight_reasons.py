import asyncio
from copy import deepcopy
import json
from pathlib import Path
import ssl

import httpx
import numpy as np
import pytest

import main
from src.collector.meta import collect_meta
from src.collector.riot_api import RiotAPI
from src.common.config import AppConfig
from src.common.metadata import load_player_pool
from src.common.types import Role, TeamSide
from src.etl.build_matrices import build_matrices
from src.engine.loaders import load_engine
from src.lcu import connector as connection_module
from src.lcu.preflight import check_lcu, print_check, validate_artifacts
from tests.test_lcu_connector import credentials, response_for
from tests.test_phase2_etl import dataset
from tests.test_phase2_history import match, NOW
from tests.test_phase3_engine import sim, draft, wildcard_sim
from tests.test_dashboard import render_text
from src.tui.dashboard import Dashboard
from src.lcu.connector import LcuSnapshot


@pytest.fixture
def files(tmp_path):
    dataset(tmp_path);artifact=tmp_path/'artifacts'
    build_matrices(tmp_path/'games.parquet',artifact,patch='16.22')
    pool=tmp_path/'my_pool.json'
    pool.write_text(json.dumps(dict(game_name='private-name',tag_line='tag',primary_role='BOTTOM',pool=[
        dict(champion_id=498,role='BOTTOM',comfort_weight=1,pinned=True)])))
    return artifact,pool


async def test_preflight_lobby_is_ready_without_champ_select_and_without_secret_output(files,capsys):
    artifact,pool=files;requests=[]
    def handle(req):
        requests.append(req)
        return httpx.Response(200,json={'phase':'Lobby'})
    result=await check_lcu(AppConfig(),artifact,pool_path=pool,discover=credentials,transport=httpx.MockTransport(handle))
    assert result['ready'] and result['exit_code']==0
    assert len(requests)==1 and requests[0].url.host=='127.0.0.1' and requests[0].method=='GET'
    assert next(c for c in result['checks'] if c['name']=='SSL')['status']=='WARN'
    print_check(result);output=capsys.readouterr().out
    assert 'test-token' not in output and 'private-name' not in output
    assert 'GOTOWE' in output and 'nie weryfikuje' in output


async def test_preflight_reads_champ_select_only_when_present(files):
    artifact,pool=files;calls=[]
    def handle(req):calls.append(req);return response_for(req)
    result=await check_lcu(AppConfig(),artifact,pool_path=pool,discover=credentials,transport=httpx.MockTransport(handle))
    assert result['ready'] and len(calls)==2
    assert all(r.url.host=='127.0.0.1' and r.method=='GET' for r in calls)


async def test_preflight_offline_never_discovers_or_opens_socket(files):
    artifact,pool=files
    result=await check_lcu(AppConfig(),artifact,pool_path=pool,offline=True,discover=lambda:pytest.fail('discovery in offline mode'))
    assert result['exit_code']==0 and result['local_files_ready'] and not result['ready']


@pytest.mark.parametrize('missing', ['splits.parquet', 'champion_map.json'])
async def test_preflight_fails_if_dashboard_bootstrap_file_is_missing(files, tmp_path, monkeypatch, missing):
    import src.lcu.preflight as module

    artifact, pool = files
    if missing == 'splits.parquet':
        (artifact / missing).unlink()
    else:
        monkeypatch.setattr(module, 'ARTIFACTS_DIR', tmp_path)
    result = await check_lcu(AppConfig(), artifact, pool_path=pool, offline=True)
    assert not result['local_files_ready'] and result['exit_code'] == 1
    assert any(check['status'] == 'FAIL' and missing in check['message'] for check in result['checks'])


def test_ban_support_survives_copy_without_raw_data(files, tmp_path):
    artifact, _ = files
    raw_root = tmp_path / 'raw'
    model = load_engine(artifact, AppConfig(), raw_root=raw_root, include_personal=False)
    support_path = artifact / 'runtime_support.json'
    support = json.loads(support_path.read_text(encoding='utf-8'))
    support.update(api_scope='original-local-cache', ban_observed=50)
    support['ban_counts'][0] = 20
    support_path.write_text(json.dumps(support), encoding='utf-8')
    original = support_path.read_bytes()

    portable_model = load_engine(artifact, AppConfig(), raw_root=raw_root, include_personal=False)

    assert portable_model.data.metadata['ban_observed_matches'] == 50
    assert portable_model.data.ban_rates[0] == pytest.approx(0.4)
    assert model.data.metadata['ban_observed_matches'] == 0
    assert support_path.read_bytes() == original


async def test_preflight_missing_client_and_permission_diagnostics_are_safe(files,tmp_path,monkeypatch):
    artifact,pool=files
    monkeypatch.setattr(connection_module.psutil,'process_iter',lambda *a:[])
    cfg=AppConfig(league={'client_path':tmp_path,'macos_path':str(tmp_path),'windows_path':str(tmp_path)})
    result=await check_lcu(cfg,artifact,pool_path=pool)
    assert not result['ready'] and result['exit_code']==1
    assert result['discovery'][0]['status']=='missing'
    original=Path.read_text
    def fail(path,*args,**kw):
        if path.name=='lockfile':raise PermissionError('secret in OS error')
        return original(path,*args,**kw)
    monkeypatch.setattr(Path,'read_text',fail)
    result=await check_lcu(cfg,artifact,pool_path=pool)
    assert result['discovery'][0]['status']=='permission_denied'
    assert 'secret in OS error' not in json.dumps(result)


@pytest.mark.parametrize('kind',['npz_missing','npz_checksum','metadata_invalid','pool_invalid','ca_invalid'])
async def test_preflight_bad_local_files_never_report_ready(files,tmp_path,kind):
    artifact,pool=files;cfg=AppConfig()
    if kind=='npz_missing':(artifact/'engine_cache.npz').unlink()
    elif kind=='npz_checksum':(artifact/'engine_cache.npz').write_bytes(b'bad checksum')
    elif kind=='metadata_invalid':(artifact/'metadata.json').write_text('[]')
    elif kind=='pool_invalid':pool.write_text('secret-token-invalid-json')
    else:
        ca=tmp_path/'bad.pem';ca.write_text('invalid CA');cfg.lcu.ca_bundle=ca
    result=await check_lcu(cfg,artifact,pool_path=pool,offline=True)
    assert not result['local_files_ready'] and result['exit_code']==1
    assert 'secret-token' not in json.dumps(result)


@pytest.mark.parametrize('status',[401,403,429,503])
async def test_preflight_auth_and_unavailable_are_not_ready_or_retried(files,status):
    artifact,pool=files;calls=[]
    def handler(req):calls.append(req);return httpx.Response(status,headers={'Retry-After':'120'})
    result=await check_lcu(AppConfig(),artifact,pool_path=pool,discover=credentials,transport=httpx.MockTransport(handler))
    assert not result['ready'] and len(calls)==1 and result['exit_code']==1


async def test_preflight_distinguishes_ssl_handshake_failure(files):
    artifact,pool=files
    def handler(req):
        try:raise ssl.SSLCertVerificationError('secret certificate text')
        except ssl.SSLError as exc:raise httpx.ConnectError('private-token',request=req) from exc
    result=await check_lcu(AppConfig(),artifact,pool_path=pool,discover=credentials,transport=httpx.MockTransport(handler))
    assert not result['ready'] and any('Błąd SSL/TLS' in c['message'] for c in result['checks'])
    assert 'private-token' not in json.dumps(result) and 'secret certificate' not in json.dumps(result)


async def test_preflight_during_game_is_connected_but_not_ready_for_next_lobby(files):
    artifact,pool=files
    result=await check_lcu(AppConfig(),artifact,pool_path=pool,discover=credentials,
                          transport=httpx.MockTransport(lambda r:httpx.Response(200,json={'phase':'InProgress'})))
    assert not result['ready'] and result['gameflow_phase']=='InProgress'
    assert next(c for c in result['checks'] if c['name']=='LCU')['status']=='OK'


def test_check_lcu_cli_exit_codes_offline_and_disconnected(files,monkeypatch,capsys):
    artifact,pool=files
    import src.lcu.preflight as module
    original=module.load_player_pool
    monkeypatch.setattr(module,'load_player_pool',lambda path=None:original(pool))
    monkeypatch.setattr(module,'discover_credentials',lambda *a,**kw:None)
    assert main.main(['check-lcu','--artifact-dir',str(artifact),'--offline'])==0
    assert 'połączenie LCU niezweryfikowane' in capsys.readouterr().out
    assert main.main(['check-lcu','--artifact-dir',str(artifact)])==1
    assert 'NIEGOTOWE' in capsys.readouterr().out


@pytest.mark.parametrize('side',[TeamSide.BLUE,TeamSide.RED])
def test_reasons_use_weighted_components_and_sum_to_conditional_math_delta(side):
    s=sim();state=draft();state.my_side=side
    for i,p in enumerate(state.my_team):
        if i!=3:p.champion_id=i+1;p.is_locked=True
    for i,p in enumerate(state.their_team):p.champion_id=i+10;p.is_locked=True
    s.model.scoring_coefficients=np.array([.2,0,.6,1.7,.4,0,0])
    report=s.analyze(state);pick=report['recommendations'][3]['top_picks'][0]
    explanation=pick['explanation'];effects=explanation['effects_logit']
    assert effects['synergy']==0 and 'synergia' not in pick['reason']
    assert sum(effects.values())==pytest.approx(explanation['total_logit_delta'])
    own,enemy=s._prepare(state)[0];node=s.data.node(pick['champion_id'],3)
    expected=s.data.opponent[node,enemy[3]]*s.model.weights.role_pairs[3,3]*.6
    assert effects['lane']==pytest.approx(expected)
    assert explanation['ml_and_preference_utility_excluded']


def test_reasons_do_not_invent_a_lane_opponent_or_modify_rank_probabilities():
    s=wildcard_sim();state=draft()
    with_reason=s.analyze(state)
    s._explain_local_picks=lambda *args:None
    plain=s.analyze(state)
    for before,after in zip(plain['recommendations'][3]['top_picks'],with_reason['recommendations'][3]['top_picks']):
        assert before['p_win']==after['p_win'] and before['recommendation_utility']==after['recommendation_utility']
        assert after['explanation']['effects_logit']['lane']==0 and 'linia ?' in after['reason']


def test_reason_is_visible_for_primary_and_wildcard_without_wrapping_extra_rows():
    s=wildcard_sim();state=draft();state.my_bans=[498,222]
    d=Dashboard(s,{'145':"Kai'Sa",'1':'Ashe','2':'Jhin','3':'Sivir'})
    d.consume(LcuSnapshot('ok','ChampSelect',state));text=render_text(d,132,42)
    assert 'Dlaczego' in text and 'linia ?' in text and 'Wildcard' in text
    assert len(text.splitlines())<=42


async def test_max_matches_is_per_cluster_per_run_and_excludes_accepted_history(tmp_path):
    cfg=AppConfig(riot_api_key='test',league={'platform':'eun1','routing':'europe'})
    prefix={'europe':'EUN1','americas':'NA1','asia':'KR'}
    async def handler(req):
        host=req.url.host.split('.')[0];path=req.url.path
        if '/league/' in path:return httpx.Response(200,json={'entries':[{'puuid':host}]})
        if path.endswith('/ids'):return httpx.Response(200,json=[f'{prefix[host]}_{i}' for i in (1,2,3)])
        mid=path.rsplit('/',1)[-1]
        return httpx.Response(200,json=match(mid))
    async with RiotAPI(cfg,transport=httpx.MockTransport(handler)) as api:
        args=dict(patch='16.22',root=tmp_path,platforms=['eun1','na1','kr'],max_players=1,max_matches=1,
                  target_games=6,timeline_limit=0,api=api,now=NOW,progress=lambda _:None)
        first=await collect_meta(cfg,**args)
        second=await collect_meta(cfg,**args)
    assert first['accepted_total']==3 and not first['target_reached']
    assert second['accepted_total']==6 and second['accepted_this_run']==3 and second['target_reached']
    assert all(v['processed']==1 for v in second['workers'].values())

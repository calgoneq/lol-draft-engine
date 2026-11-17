import asyncio
from dataclasses import replace
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from src.common.config import AppConfig
from src.common.types import Role
from src.lcu.capture import replay
from src.lcu.connector import LcuSnapshot
from src.tui.dashboard import Dashboard, SessionCounter, run_dashboard
from src.tui.formatting import gold
from tests.test_phase3_engine import sim, draft, wildcard_sim


def render_text(dashboard, width=160, height=50):
    output=StringIO();console=Console(file=output,width=width,height=height,color_system=None)
    console.print(dashboard.render(width,height))
    return output.getvalue()


def test_gold_format_preserves_missing_and_sign_without_negative_zero():
    assert [gold(v) for v in (None,float('nan'),62.3,-239.8,-.1)]==['—','—','+62g','-240g','0g']


def test_dashboard_semantic_gate_ignores_counter_time_and_repeated_snapshots():
    d=Dashboard(sim(),{},clock=lambda:100.)
    first=LcuSnapshot('ok','ChampSelect',draft())
    assert d.consume(first)
    previous_report=d.report
    state=first.state.model_copy(deep=True);state.counter=1000;state.last_update_hash='untrusted'
    assert not d.consume(replace(first,state=state))
    assert d.report is previous_report and d.update_count==1
    state.my_bans=[498]
    assert d.consume(replace(first,state=state))
    assert 498 not in {p['champion_id'] for p in d.report['recommendations'][3]['top_picks']}
    assert d.consume(LcuSnapshot('disconnected'))
    text=render_text(d)
    assert 'nie jest uruchomiony' in text and 'P(win)' not in text
    assert d.consume(first) and d.report['active']


def test_replay_render_keeps_ten_players_original_locks_and_readable_four_panels():
    d=Dashboard(sim(),{'61':'Orianna','103':'Ahri'},replay_mode=True,role='BOTTOM',clock=lambda:0.)
    frames=list(replay(Path('tests/fixtures/lcu/swaps.json')))
    for snapshot in frames[:-1]:d.consume(snapshot)
    events=d.report['pick_events'].copy()
    d.consume(frames[-1])
    assert d.report['pick_events']==events
    assert d.snapshot.state.local_role==Role.BOTTOM
    text=render_text(d)
    for expected in ('1 · Stan draftu','2 · Ranking','3 · Top 3','4 · Wpływ','NIEKALIBROWANE',
                     'GD@15','Pierwotny lock','Orianna','Ahri','Sesja: 0','baseline'):
        assert expected in text
    assert len(d.report['recommendations'])==10
    compact=render_text(d,90,30)
    assert 'układ 2×2' in compact and '4 · Wpływ' in compact


def test_wildcard_has_its_own_section_when_pool_depleted():
    s=wildcard_sim();d=Dashboard(s,{'1':'Ashe','2':'Jhin','3':'Sivir'})
    state=draft();state.my_bans=[498,222]
    d.consume(LcuSnapshot('ok','ChampSelect',state))
    text=render_text(d,132,42)
    assert 'Wildcard · pula ma mniej niż 2 opcje' in text
    assert len(text.splitlines())<=42
    assert {p['champion_id'] for p in d.report['recommendations'][3]['top_picks']}=={145}


def flow(phase,game=1,queue=420,status='ok'):
    return LcuSnapshot(status,phase,gameflow={'gameData':{'gameId':game,'queue':{'id':queue}}})


def test_session_counts_observed_ranked_starts_not_drafts_reconnects_or_other_queues():
    counter=SessionCounter()
    for phase in ('ChampSelect','GameStart','Lobby'):
        counter.observe(flow(phase),0)
    assert counter.games==0
    counter.observe(flow('InProgress'),60)
    counter.observe(flow('Unknown',status='disconnected'),120)
    counter.observe(flow('InProgress'),180)
    assert counter.games==1
    counter.observe(flow('EndOfGame'),200)
    counter.observe(flow('InProgress',2,400),300)
    assert counter.games==1
    counter.observe(flow('InProgress',3),400)
    assert counter.games==2
    counter.observe(flow('EndOfGame',3),500)
    counter.observe(flow('InProgress',4),4200)
    assert counter.games==1 and counter.elapsed_minutes==0


def test_new_game_is_a_semantic_change_even_if_gameflow_phase_was_missed():
    assert flow('InProgress',1).change_key!=flow('InProgress',2).change_key
    d=Dashboard(sim(),{},clock=lambda:0.)
    assert d.consume(flow('InProgress',1))
    assert not d.consume(flow('InProgress',1))
    assert d.consume(flow('InProgress',2))
    assert d.session.games==2
    malformed=LcuSnapshot('ok','Unknown',gameflow={'gameData':['transient']})
    assert d.consume(malformed)  # Missing nested flow fields are not a game start.
    assert d.session.games==2


async def test_live_runner_refreshes_only_changes_and_restores_live_on_cancel(monkeypatch):
    import src.tui.dashboard as module
    calls=[]
    class FakeLive:
        def __init__(self,**kwargs):assert kwargs['auto_refresh'] is False
        def __enter__(self):calls.append('enter');return self
        def __exit__(self,*args):calls.append('exit')
        def update(self,renderable,refresh):assert refresh;calls.append('refresh')
    monkeypatch.setattr(module,'Live',FakeLive)
    async def stream():
        first=LcuSnapshot('ok','ChampSelect',draft())
        yield first
        yield first
        yield LcuSnapshot('disconnected')
        yield first
        raise asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await run_dashboard(AppConfig(),Path('unused'),simulator=sim(),snapshots=stream(),
                            console=Console(file=StringIO(),width=160,height=50))
    assert calls==['enter','refresh','refresh','refresh','exit']


async def test_replay_cli_path_uses_same_dashboard_pipeline():
    output=StringIO()
    dashboard=await run_dashboard(AppConfig(),Path('unused'),simulator=sim(),interval=0,
        replay_path=Path('tests/fixtures/lcu/swaps.json'),role='BOTTOM',
        console=Console(file=output,width=160,height=50))
    assert dashboard.update_count>1
    assert len(dashboard.report['pick_events'])==2
    assert 'REPLAY' in output.getvalue()


async def test_role_override_cannot_be_silently_applied_to_live_client():
    with pytest.raises(ValueError,match='only with --replay'):
        await run_dashboard(AppConfig(),Path('unused'),role='BOTTOM',simulator=sim())

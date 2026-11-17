from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from src.common.config import EngineSettings
from src.common.metadata import PlayerPool
from src.common.types import Role, TeamSide, DraftState, PlayerSlot
from src.engine.activity import ActivityGate
from src.engine.flex_solver import solve_flex
from src.engine.math_model import EngineData, MathModel, ModelWeights, PersonalBayes, hierarchical_strength, coalitions, shapley_values, sigmoid
from src.engine.simulator import Simulator, DraftAnalyzer, lower_tail_cvar
from src.lcu.capture import replay

NOW=1800000000000


def engine_data(size=173):
    ids=np.array(sorted(set(range(1,size+1))|{498,222,145,238}))
    n=1+len(ids)*5;rng=np.random.default_rng(123)
    a=rng.normal(0,.03,(n,n));opponent=(a-a.T)/2;opponent[0,:]=0;opponent[:,0]=0
    a=rng.normal(0,.03,(n,n));ally=(a+a.T)/2;ally[0,:]=0;ally[:,0]=0;np.fill_diagonal(ally,0)
    base=rng.normal(0,.1,n);base[0]=0
    count=np.full(n,100);count[0]=0
    comp=rng.uniform(.1,.8,(n,9));comp[:,:3]/=comp[:,:3].sum(axis=1,keepdims=True);comp[0]=0
    gd=rng.normal(0,300,n);gd[0]=np.nan
    return EngineData(ids,base,count,np.full((len(ids),5),.2),comp,opponent,ally,gd,np.zeros(n),np.zeros(n),
        np.full(len(ids),.05),.03,{'calibrated':False,'ban_observed_matches':100},np.full(n,3.),np.full((n,2),20),np.full(n,30))


def pool():
    return PlayerPool(game_name='test',tag_line='EU',primary_role='BOTTOM',off_role_mode='safe_meta',
        pool=[dict(champion_id=c,role='BOTTOM',comfort_weight=w,pinned=True) for c,w in [(498,1.),(222,.8),(145,.6)]])


def draft(role=Role.BOTTOM):
    roles=list(Role); local=roles.index(role)
    return DraftState(is_in_champ_select=True,my_side=TeamSide.BLUE,game_id=42,local_role=role,local_player_cell_id=local,
        my_team=[PlayerSlot(cell_id=i,assigned_position=r,is_local_player=i==local) for i,r in enumerate(roles)],
        their_team=[PlayerSlot(cell_id=i+5) for i in range(5)],history_complete=True)


def sim(data=None,settings=None):
    model=MathModel(data or engine_data());model.as_of_ms=NOW;model.history_rows=[]
    return Simulator(model,pool(),settings)


def history_row(cid=498,role='BOTTOM',age=1,mid='m',patch='16.22',win=True):
    return dict(match_id=mid,puuid='mine',champion_id=cid,role=role,game_start_ms=NOW-int(age*86400000),
                game_end_ms=NOW-int(age*86400000)+1800000,win=win,patch=patch,enemy_champion_id=222,role_reliable=True)


def test_joint_flex_permutations_and_locked_roles():
    priors=np.full((5,5),.01);priors[:,1]=.96
    result=solve_flex([1,2,3,4,5],priors,cell_ids=[5,6,7,8,9],locked_enemy_roles={5:Role.TOP})
    assert len(result.assignments)==24
    assert all(len(set(a))==5 for a in result.assignments)
    np.testing.assert_allclose(result.marginals.sum(axis=0),1)
    np.testing.assert_allclose(result.marginals.sum(axis=1),1)
    assert result.map_roles[0]==0
    with pytest.raises(ValueError):solve_flex([1,2],priors[:2],locked_enemy_roles={0:Role.TOP,1:Role.TOP})
    empty=solve_flex([],np.zeros((0,5)));assert empty.assignments.shape==(1,0)
    assert solve_flex([1,2],np.zeros((2,5))).prior_fallback


def test_hierarchy_gamma_and_zero_counts():
    p=hierarchical_strength(np.array([10,0]),[.6,.5],[.5,.5],[.9,.9],n_diamond=20,k1_cap=20,k0=0,k2=20,gamma=[0,1])
    np.testing.assert_allclose(p,[16/30,28/40])
    assert hierarchical_strength(0,.5,.5,.5,n_diamond=0,k1_cap=0,k0=0,k2=0)==.5


def test_personal_all_patches_decay_and_no_future_leakage():
    data=engine_data();rows=[history_row(age=1,mid='1'),history_row(age=50,mid='2',patch='16.19',win=False),
        history_row(age=91,mid='old'),history_row(age=-1,mid='future')]
    model=PersonalBayes.from_rows(rows,data,as_of_ms=NOW)
    assert model.summary['games_used']==2 and model.summary['patches']==['16.19','16.22']
    assert model.summary['W']==pytest.approx(2**(-1/45)+2**(-50/45))
    assert model.summary['n_eff']!=pytest.approx(model.summary['W'])
    node=data.node(498,3);prior=float(sigmoid(data.base[node]));w1=2**(-1/45);w2=2**(-50/45)
    expected=(w1+50*prior)/(w1+w2+50)
    assert sigmoid(data.base[node]+model.champion_offset[node])==pytest.approx(expected)
    reset=PersonalBayes.from_rows(rows,data,as_of_ms=NOW,resets={498:NOW-10*86400000})
    assert reset.summary['games_used']==1


def test_recency_pins_soft_comfort_offrole_hard_exclusion_and_no_logit_change():
    settings=EngineSettings(recency_min_games=5,recency_window_days=60)
    rows=[history_row(age=80,mid=str(i)) for i in range(6)]
    gate=ActivityGate(rows,as_of_ms=NOW,settings=settings,primary_role=Role.BOTTOM)
    p=pool().pool[0];state=gate.entry(p)
    assert state['active'] and state['low_recent_activity'] and state['effective_comfort']==.8
    assert not gate.entry(p.model_copy(update={'pinned':False}))['active']
    assert not gate.entry(p.model_copy(update={'role':Role.TOP}))['active']
    assert not gate.entry(p.model_copy(update={'enabled':False}))['active']
    data=engine_data();model=MathModel(data);model.history_rows=rows;model.as_of_ms=NOW
    stale=Simulator(model,pool(),settings);fresh=Simulator(model,pool(),EngineSettings(recency_window_days=90))
    a=stale.analyze(draft());b=fresh.analyze(draft())
    ar={x['champion_id']:x for x in a['recommendations'][3]['top_picks']};br={x['champion_id']:x for x in b['recommendations'][3]['top_picks']}
    assert ar[498]['p_win']==br[498]['p_win']
    assert ar[498]['recommendation_utility']<br[498]['recommendation_utility']


def test_shapley_three_way_interaction_dummy_and_efficiency():
    masks=coalitions(5)
    v=3*masks[:,0]+6*(masks[:,0]&masks[:,1]&masks[:,2])+2
    np.testing.assert_allclose(shapley_values(v,5),[5,2,2,0,0])
    data=engine_data();model=MathModel(data,weights=ModelWeights(spike_trap=.3))
    own=[data.node(i+1,i) for i in range(5)];enemy=[data.node(i+10,i) for i in range(5)]
    result=model.attribution(own,enemy,side=1)
    assert result['values'].sum()+result['baseline']==pytest.approx(result['total'],abs=1e-12)
    assert result['baseline']==pytest.approx(data.side_bias)
    small=model.team_attribution(own,enemy,side=1)
    assert small['values'].sum()+small['baseline']==pytest.approx(small['total'],abs=1e-12)
    a=model.score_batch(own,enemy,side=1);b=model.score_batch(enemy,own,side=-1)
    np.testing.assert_allclose(a,-b,atol=1e-12)
    own[0]=0;result=model.attribution(own,enemy,side=1)
    assert result['values'][0]==pytest.approx(0)


def test_weighted_cvar_fractional_boundary_and_degenerate_distribution():
    assert lower_tail_cvar([.1,.5,.9],[.1,.8,.1],.15)[0]==pytest.approx((.1*.1+.5*.05)/.15)
    assert lower_tail_cvar([.1,.5,.9],[0,1,0],.15)[0]==pytest.approx(.5)
    with pytest.raises(ValueError):lower_tail_cvar([1,2],[0,0])


def test_main_pool_hard_limits_ban_hover_protection_and_enemy_spells_ignored():
    s=sim();state=draft();state.my_team[0].hover_champion_id=1;state.my_bans=[2]
    result=s.analyze(state)
    assert {r['champion_id'] for r in result['recommendations'][3]['top_picks']}=={498,222,145}
    assert not ({1,2,498,222,145}&{r['champion_id'] for r in result['bans']})
    for p in state.their_team:p.spell1_id=11;p.assigned_position=Role.JUNGLE
    other=s.analyze(state)
    assert other['enemy_role_probabilities']==result['enemy_role_probabilities']
    assert other['p_win']==result['p_win']
    assert len(result['recommendations'])==10


def test_offrole_top_five_filters_difficulty_otp_and_master_support():
    data=engine_data();data.difficulty[data.node(1,0)]=9
    data.otp[data.node(2,0)]=.5
    data.master_counts[data.node(3,0)]=0
    data.difficulty[data.node(4,0)]=np.nan
    s=sim(data);result=s.analyze(draft(Role.TOP));local=result['recommendations'][0]
    assert local['mode']=='Auto-Fill Safe' and len(local['top_picks'])==5
    assert not {1,2,3,4}&{x['champion_id'] for x in local['top_picks']}
    assert all(x['cvar_loss']==0 for x in local['top_picks'])
    data.master_counts[:]=0
    assert s.analyze(draft(Role.TOP))['recommendations'][0]['reason']=='insufficient_safe_meta_support'


def test_preference_does_not_change_probability_and_unknown_side_is_not_blue():
    data=engine_data();a=sim(data).analyze(draft());b=sim(data,EngineSettings(early_preference_weight=.2)).analyze(draft())
    for cid in (498,222,145):
        ra=next(x for x in a['recommendations'][3]['top_picks'] if x['champion_id']==cid)
        rb=next(x for x in b['recommendations'][3]['top_picks'] if x['champion_id']==cid)
        assert ra['p_win']==rb['p_win'] and ra['recommendation_utility']!=rb['recommendation_utility']
    state=draft();state.my_side=None
    result=sim(data).analyze(state)
    assert result['p_win'] is None and not result['dodge_warning']
    assert not a['dodge_warning'] and 'uncalibrated_phase3_model' in a['warnings']


def test_observed_regret_and_shift_are_frozen_across_finalization_trade():
    analyzer=DraftAnalyzer(sim())
    frames=list(replay(Path('tests/fixtures/lcu/swaps.json')))
    outputs=[analyzer.update(snapshot.state) for snapshot in frames]
    assert len(outputs[-1]['pick_events'])==2
    assert outputs[-1]['pick_events']==outputs[-2]['pick_events']
    assert [p['champion_id'] for p in outputs[-1]['pick_events']]==[61,103]
    assert all(p['pick_regret'] is None or p['pick_regret']<=0 for p in outputs[-1]['pick_events'])
    late=DraftAnalyzer(sim());assert late.update(frames[-1].state)['pick_events']==[]


def test_bans_respond_to_locked_draft_and_spike_trap_can_be_enabled():
    s=sim();state=draft();before={r['champion_id']:r['expected_threat'] for r in s.bans(state,3)}
    state.my_team[0].champion_id=8;state.my_team[0].is_locked=True
    after={r['champion_id']:r['expected_threat'] for r in s.bans(state,3)}
    assert any(before[c]!=after[c] for c in before.keys()&after.keys())
    data=s.data;own=np.array([data.node(c,r) for r,c in enumerate([1,2,3,4,5])]);enemy=np.array([data.node(c,r) for r,c in enumerate([6,7,8,9,10])])
    data.early_late[own]=.5;data.early_late[enemy]=0
    base=MathModel(data).score_batch(own,enemy)[0]
    trap=MathModel(data,weights=ModelWeights(spike_trap=1)).score_batch(own,enemy)[0]
    assert trap<base


def test_local_pick_regret_uses_the_actual_previous_decision_context():
    from src.common.types import PickRecord
    s=sim();analyzer=DraftAnalyzer(s);before=draft()
    initial=analyzer.update(before)
    candidates=initial['recommendations'][3]['top_picks']
    chosen=candidates[-1];expected_regret=chosen['recommendation_utility']-candidates[0]['recommendation_utility']
    after=before.model_copy(deep=True)
    after.my_team[3].champion_id=chosen['champion_id'];after.my_team[3].is_locked=True
    after.pick_history=[PickRecord(action_id=10,actor_cell_id=3,champion_id=chosen['champion_id'],order=0,is_ally_action=True)]
    result=analyzer.update(after);event=result['pick_events'][0]
    assert event['reason'] is None and event['pick_regret']==pytest.approx(expected_regret)
    assert event['marginal_shift']==pytest.approx(result['p_win']-initial['p_win'])
    final=after.model_copy(deep=True);final.phase='FINALIZATION';final.my_team[0].champion_id=chosen['champion_id'];final.my_team[3].champion_id=8
    assert analyzer.update(final)['pick_events']==result['pick_events']


def test_enemy_role_override_is_shared_by_pick_and_ban_scoring():
    data=engine_data();index=data.champion_index[1]
    data.role_priors[index]=[1,0,0,0,0]
    state=draft();state.their_team[0].champion_id=1;state.their_team[0].is_locked=True
    constrained=sim(data).analyze(state,locked_enemy_roles={5:Role.MIDDLE})
    # Independent equivalent scenario: role prior identifies MIDDLE without an override.
    data.role_priors[index]=[0,0,1,0,0]
    inferred=sim(data).analyze(state)
    assert constrained['enemy_map_roles']==inferred['enemy_map_roles']
    assert constrained['bans']==inferred['bans']
    assert constrained['recommendations']==inferred['recommendations']


@pytest.mark.parametrize('damage_channel',[0,1])
def test_damage_skew_only_triggers_against_full_team_capacity(damage_channel):
    data=engine_data();data.composition[:]=0
    own=np.array([data.node(i+1,i) for i in range(5)])
    enemy=np.array([data.node(i+10,i) for i in range(5)])
    data.composition[own,damage_channel]=1;data.composition[enemy,6]=1
    model=MathModel(data,weights=ModelWeights(cc_deficit=0,archetype=0))
    for count in (0,1,2,3):
        partial=own.copy();partial[count:]=0
        assert model._penalties(partial[None,:],enemy[None,:])[0]==0
    assert model._penalties(own[None,:],enemy[None,:])[0]==pytest.approx((1-.72)**2*5)


def test_personal_matchup_prior_matches_scoring_enemy_base_and_role_weight():
    data=engine_data();node=data.node(498,3);enemy=data.node(222,3)
    data.base[node]=.2;data.base[enemy]=.7;data.opponent[node,enemy]=.3
    role_pairs=np.eye(5)*.4
    rows=[history_row(age=1,win=True)]
    personal=PersonalBayes.from_rows(rows,data,as_of_ms=NOW,role_pairs=role_pairs)
    prior=float(sigmoid(.2-.7+.4*.3+personal.champion_offset[node]))
    w=2**(-1/45);expected=(w+80*prior)/(w+80)
    model=MathModel(data,personal,ModelWeights(damage_skew=0,cc_deficit=0,archetype=0,role_pairs=role_pairs))
    own=[0,0,0,node,0];opponent=[0,0,0,enemy,0]
    assert sigmoid(model.score_batch(own,opponent,local_role=3)[0])==pytest.approx(expected)
    with pytest.raises(ValueError,match='Rebuild personal'):
        MathModel(data,personal)


def wildcard_sim():
    data=engine_data();data.base[:]=0;data.opponent[:]=0;data.ally[:]=0;data.side_bias=0
    data.difficulty[:]=np.nan
    for cid in (1,2,3):data.difficulty[data.node(cid,3)]=3
    s=sim(data);s.model.weights=ModelWeights(damage_skew=0,cc_deficit=0,archetype=0)
    return s


def test_wildcard_compares_same_response_expectation_and_stays_separate():
    s=wildcard_sim();state=draft()
    assert not s.analyze(state)['wildcard']['top_picks']  # Equal strength: no artificial empty-lane advantage.
    s.data.base[s.data.node(1,3)]=.5
    result=s.analyze(state);wild=result['wildcard']['top_picks']
    assert [p['champion_id'] for p in wild]==[1]
    assert wild[0]['p_win_gain']>=.03 and wild[0]['trigger']=='probability_gain'
    assert wild[0]['cvar_loss']==0
    assert {p['champion_id'] for p in result['recommendations'][3]['top_picks']}=={498,222,145}
    s.settings.wildcard_min_p_win_gain=wild[0]['p_win_gain']+1e-6
    assert not s.analyze(state)['wildcard']['top_picks']


def test_wildcard_depletion_bans_safety_unknown_side_and_locked_primary():
    s=wildcard_sim();state=draft();state.my_bans=[498,222,1]
    s.data.difficulty[s.data.node(2,3)]=9
    result=s.analyze(state)
    assert result['wildcard']['pool_options']==1
    assert [p['champion_id'] for p in result['wildcard']['top_picks']]==[3]
    assert result['wildcard']['top_picks'][0]['trigger']=='pool_depleted'
    state.my_side=None
    assert s.analyze(state)['wildcard']['top_picks'][0]['p_win_gain'] is None
    state.my_team[3].champion_id=145;state.my_team[3].is_locked=True
    assert not s.analyze(state)['wildcard']['top_picks']
    assert not s.analyze(draft(Role.MIDDLE))['wildcard']['top_picks']
    state=draft();state.my_bans=[498,222,145]
    assert len(s.analyze(state)['wildcard']['top_picks'])<=2
    s.settings.wildcard_enabled=False
    assert not s.analyze(state)['wildcard']['top_picks']

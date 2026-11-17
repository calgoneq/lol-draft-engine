from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from lightgbm import LGBMClassifier

from src.common.config import AppConfig, EngineSettings
from src.common.types import Role, TeamSide
from src.engine.math_model import hierarchical_strength, ModelWeights, sigmoid
from src.ml.calibrate_weights import fit_positive_logistic, logits, chronological_oof_logits
from src.ml.dataset import Examples, load_examples
from src.ml.features import aggregate_features, engine_signature
from src.ml.metrics import metrics, paired_block_interval, dodge_gate
from src.ml.pipeline import set_setting
from src.ml.runtime import ResidualRuntime
from tests.test_phase3_engine import engine_data, sim, draft


def test_hierarchy_uses_actual_diamond_count_and_neutral_prior():
    assert hierarchical_strength(10,.9,.99,.5,n_diamond=0,k0=100)==pytest.approx(59/110)
    assert hierarchical_strength(10,.9,.8,.5,n_diamond=2,k0=100)==pytest.approx((9+1.6+50)/112)
    assert hierarchical_strength(10,.9,.8,.5,n_diamond=200,k0=100,k1_cap=50)==pytest.approx((9+40+50)/160)
    assert hierarchical_strength(0,.5,.5,.5,n_diamond=0,n_unknown=10,p_unknown=.8)==pytest.approx(58/110)
    with pytest.raises(ValueError):hierarchical_strength(10,.9,.8,.5,n_diamond=-1)


def test_global_min_support_is_not_a_pick_rate_cutoff_and_confidence_does_not_change_p():
    data=engine_data();data.counts[data.node(1,2)]=19;data.counts[data.node(2,2)]=20
    s=sim(data);state=draft()
    assert 1 not in s._available(state,2) and 2 in s._available(state,2)
    own,enemy=s._prepare(state)[0]
    ranked=s._rank(state,own,enemy,2,0,[2],1,3)
    alternative=sim(data,EngineSettings(global_confidence_weight=0))._rank(state,own,enemy,2,0,[2],1,3)
    assert ranked[0]['p_win']==alternative[0]['p_win']
    assert ranked[0]['recommendation_utility']<alternative[0]['recommendation_utility']
    s.model.scoring_coefficients[0]=.1
    scaled=s._rank(state,own,enemy,2,0,[2],1,3)
    assert scaled[0]['confidence_penalty']==pytest.approx(.1*ranked[0]['confidence_penalty'])


def test_ban_opportunity_cost_keeps_adc_synergy_and_prefers_one_sided_counter():
    data=engine_data();data.base[:]=0;data.ally[:]=0;data.opponent[:]=0;data.counts[:]=0;data.composition[:]=0
    for c in (498,222,145):data.counts[data.node(c,3)]=100
    support=data.node(10,4);counter=data.node(11,4)
    data.counts[[support,counter]]=100;data.base[support]=.6;data.base[counter]=.4
    for cid in (498,222,145):
        node=data.node(cid,3);data.ally[node,support]=data.ally[support,node]=2
        data.opponent[node,counter]=-1;data.opponent[counter,node]=1
    s=sim(data);s.model.weights=ModelWeights(cc_deficit=0,archetype=0)
    state=draft()
    s.settings.ban_opportunity_weight=0
    assert s.bans(state,3)[0]['champion_id']==10
    s.settings.ban_opportunity_weight=1
    blue=s.bans(state,3);assert blue[0]['champion_id']==11
    s.model.scoring_coefficients[1]=0
    with_synergy=s.bans(state,3)
    assert with_synergy[0]['champion_id']==11
    s.settings.ban_pool_synergy_weight=0
    without_synergy=s.bans(state,3)
    support_cost=next(x for x in with_synergy if x['champion_id']==10)['ally_opportunity']
    assert support_cost>next(x for x in without_synergy if x['champion_id']==10)['ally_opportunity']
    s.settings.ban_pool_synergy_weight=1;s.model.scoring_coefficients[1]=1
    state.my_side=TeamSide.RED;red=s.bans(state,3)
    assert blue[0]['net_ban_value']<next(x for x in red if x['champion_id']==11)['net_ban_value']
    state.my_team[4].hover_champion_id=11
    assert 11 not in {p['champion_id'] for p in s.bans(state,3)}


def test_positive_logistic_refits_invalid_signs_instead_of_posthoc_clipping():
    rng=np.random.default_rng(5);x=rng.normal(size=(1000,2));y=(x[:,0]-2*x[:,1]>0).astype(float)
    fit=fit_positive_logistic(x,y)
    assert fit['coefficients'][0]>0 and fit['coefficients'][1]==0 and 1 in fit['removed']
    assert np.isfinite(logits(fit,x)).all()


def synthetic_examples(n=800):
    rng=np.random.default_rng(5);x=rng.normal(size=(n,7));y=(x[:,0]+rng.normal(size=n)>.1).astype(float)
    start=np.arange(n)*10000
    return Examples(np.ones((n,5),int),np.ones((n,5),int),y,start,start+1000,[str(i) for i in range(n)],x,x,['x'+str(i) for i in range(7)],0)


def test_oof_init_score_is_independent_of_future_outcomes_and_purges_boundaries():
    data=synthetic_examples();initial,folds=chronological_oof_logits(data)
    changed=data.y.copy();changed[600:]=1-changed[600:]
    later,_=chronological_oof_logits(replace(data,y=changed))
    np.testing.assert_allclose(initial[:600],later[:600],equal_nan=True)
    assert np.isnan(initial[:200]).all() and np.isfinite(initial[200:]).all()
    assert all(f['fit_end_ms']<f['calibration_start_ms'] and f['calibration_end_ms']<f['prediction_start_ms'] for f in folds)


def test_polars_binary_init_score_is_added_exactly_once_at_inference():
    s=sim();own=np.tile([s.data.node(i+1,i) for i in range(5)],(40,1))
    enemy=np.tile([s.data.node(i+10,i) for i in range(5)],(40,1))
    x,names=aggregate_features(s.model,own,enemy);y=np.tile([0,1],20);initial=np.where(y,.7,-.7)
    estimator=LGBMClassifier(objective='binary',n_estimators=1,min_split_gain=1e9,n_jobs=1,verbosity=-1)
    estimator.fit(pl.DataFrame(x,schema=names,orient='row'),y,init_score=initial)
    raw=estimator.booster_.predict(x,raw_score=True,num_threads=1)
    np.testing.assert_allclose(raw,0,atol=1e-6)
    runtime=ResidualRuntime(estimator.booster_,names)
    predicted,_=runtime.predict(s.model,own,enemy,initial,1)
    np.testing.assert_allclose(predicted,initial,atol=1e-6)
    red,_=runtime.predict(s.model,enemy,own,-initial,-1)
    np.testing.assert_allclose(red,-initial,atol=1e-6)
    assert not any('champion_id' in c or 'target' in c or 'duration' in c for c in names)


def test_two_stage_ml_calls_one_batch_and_does_not_certify_partial_personal_drafts():
    s=sim();state=draft()
    for i,p in enumerate(state.my_team):
        if i!=3:p.champion_id=i+1;p.is_locked=True
    for i,p in enumerate(state.their_team):p.champion_id=i+10;p.is_locked=True
    class Booster:
        def __init__(self):self.calls=[]
        def predict(self,x,**kwargs):
            self.calls.append((len(x),kwargs));return np.full(len(x),.1)
    booster=Booster();nodes=s._prepare(state)[0];_,names=aggregate_features(s.model,*nodes)
    s.model.ml_runtime=ResidualRuntime(booster,names)
    result=s.analyze(state)
    assert len(booster.calls)==1 and booster.calls[0][0]<=16
    assert booster.calls[0][1]=={'raw_score':True,'num_threads':1}
    assert not result['calibrated'] and not result['dodge_warning']
    local=result['recommendations'][3]['top_picks']
    assert all(p['ml_status']=='checked' for p in local)
    assert all(p['p_win']>p['math_p_win'] for p in local)
    assert result['attribution']['values'] and result['math_logit']==result['logit']  # Current incomplete state not passed to ML.


def test_metrics_and_gates_do_not_treat_tiny_noise_or_empty_tail_as_validation():
    y=np.tile([0,1],500);p=np.full(1000,.5)
    result=metrics(y,p)
    assert result['logloss']==pytest.approx(np.log(2)) and result['brier']==.25 and result['ece']==0
    interval=paired_block_interval(y,p,p,repeats=50)
    assert interval['logloss']==dict(delta=0.,low=0.,high=0.)
    assert not dodge_gate(y,p)['accepted']
    assert not dodge_gate([0]*10,[.2]*10)['accepted']


def test_configuration_promotion_only_updates_requested_section():
    text='[engine]\ndodge_enabled = false\n[ml]\nenabled = false\n'
    updated=set_setting(text,'ml','enabled',True)
    assert 'dodge_enabled = false' in updated and 'enabled = true' in updated


def test_pipeline_freezes_test_protocol_and_reuses_identical_report(tmp_path):
    from tests.test_phase2_etl import dataset
    from src.etl.build_matrices import build_matrices
    from src.ml.pipeline import train_phase5
    dataset(tmp_path);output=tmp_path/'artifacts'
    build_matrices(tmp_path/'games.parquet',output,patch='16.22',timelines_path=tmp_path/'timelines.parquet')
    config=AppConfig();report=train_phase5(output,config)
    assert report['actual_samples']['test']['n']==4
    assert not report['engine_accepted'] and not report['ml_accepted'] and not report['dodge_accepted']
    assert (output/'phase5'/'frozen_before_test.json').exists()
    assert train_phase5(output,config)==report
    config.ml.logistic_c=.1
    with pytest.raises(ValueError,match='already been evaluated'):train_phase5(output,config)


def test_cohort_hierarchy_does_not_relabel_unknown_players(tmp_path):
    from tests.test_phase2_etl import dataset
    from src.etl.build_matrices import build_matrices
    dataset(tmp_path);output=tmp_path/'artifacts'
    cohort=tmp_path/'cohort.parquet';pl.DataFrame({'puuid':['p0'],'tier':['DIAMOND']}).write_parquet(cohort)
    meta=build_matrices(tmp_path/'games.parquet',output,patch='16.22',cohort_path=cohort,diamond_prior_cap=5)
    assert meta['tier_observations']==[0,24,216]
    with np.load(output/'engine_cache.npz') as a:
        assert a['tier_counts'][0,0].tolist()==[0,24,0]
        expected=(5*(a['wins'][0,0]/24)+100*.5)/105
        assert a['base_wr'][0,0]==pytest.approx(expected)


def test_ml_residual_is_separate_from_exact_shapley_and_symmetric_for_red():
    s=sim();state=draft()
    for i,p in enumerate(state.my_team):p.champion_id=498 if i==3 else i+1;p.is_locked=True
    for i,p in enumerate(state.their_team):p.champion_id=i+10;p.is_locked=True
    class Booster:
        def __init__(self):self.calls=0
        def predict(self,x,**kwargs):self.calls+=1;return np.full(len(x),.1)
    booster=Booster();nodes=s._prepare(state)[0];_,names=aggregate_features(s.model,*nodes)
    s.model.ml_runtime=ResidualRuntime(booster,names)
    result=s.analyze(state)
    assert booster.calls==1 and result['ml']['batch_size']==16
    attribution=result['attribution']
    assert sum(attribution['values'])+attribution['baseline']==pytest.approx(result['math_logit'])
    assert result['logit']==pytest.approx(result['math_logit']+.1)
    assert result['p_win']==pytest.approx(sigmoid(result['logit']))
    state.my_side=TeamSide.RED;result=s.analyze(state)
    assert result['ml_delta_logit']==pytest.approx(-.1)


def test_global_calibration_is_not_blanket_certification_of_inferred_roles():
    s=sim();s.data.metadata['calibrated']=True;state=draft()
    for i,p in enumerate(state.my_team):p.champion_id=i+1;p.is_locked=True
    for i,p in enumerate(state.their_team):p.champion_id=i+10;p.is_locked=True
    assert not s.analyze(state)['calibrated']
    overrides={p.cell_id:r for p,r in zip(state.their_team,Role)}
    assert s.analyze(state,locked_enemy_roles=overrides)['calibrated']
    assert not s.analyze(state,locked_enemy_roles=overrides)['dodge_warning']

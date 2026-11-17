from dataclasses import replace
import json

import numpy as np
import polars as pl
import pytest

from src.common.config import AppConfig
from src.etl.build_matrices import build_matrices
from src.ml.cluster_bootstrap import player_components, ClusterBootstrap, evaluation_bootstraps, paired_report, improvement_supported
from src.ml.transfer_study import nested_sample, calibration_validation, select_variant, train_transfer_study
from src.ml.dataset import take_examples
from tests.test_phase2_etl import dataset
from tests.test_phase5 import synthetic_examples


def memberships(n):return np.array([[f'player-{i}-{j}' for j in range(10)] for i in range(n)])


def test_player_components_follow_all_ten_players_across_roles_and_transitive_links():
    players=memberships(5)
    players[1,9]=players[0,0]
    players[2,5]=players[1,2]
    labels=player_components(players)
    assert labels[0]==labels[1]==labels[2]
    assert labels[3]!=labels[4] and labels[3]!=labels[0]
    permuted=players[:,::-1]
    np.testing.assert_array_equal(labels,player_components(permuted))


def test_cluster_bootstrap_resamples_whole_groups_and_guards_giant_components():
    labels=np.repeat(np.arange(30),3)
    values=np.repeat(np.random.default_rng(1).normal(size=30),3)
    cluster=ClusterBootstrap(labels,repeats=1000)
    naive=ClusterBootstrap(np.arange(90),repeats=1000)
    a=cluster.interval(values)[0];b=naive.interval(values)[0]
    assert a['high']-a['low']>1.3*(b['high']-b['low'])
    assert cluster.summary['inference_reliable']
    giant=ClusterBootstrap(np.zeros(90,dtype=int))
    assert not giant.summary['inference_reliable'] and giant.summary['largest_share']==1
    y=np.tile([0.,1.],45);base=np.full(90,.5);candidate=np.where(y,.8,.2)
    paired=paired_report({'player':giant,'time':cluster},y,base,candidate)
    assert paired['player']['interval']['logloss']['high']<0
    assert not improvement_supported(paired)


def test_bootstrap_metrics_match_direct_points_and_identical_predictions_have_zero_delta():
    n=1600;players=memberships(n);plans=evaluation_bootstraps(players,repeats=100)
    y=np.tile([0.,1.],n//2);p=np.full(n,.5)
    result=plans['player'].metrics(y,p)
    assert result['logloss']['estimate']==pytest.approx(np.log(2))
    assert result['brier']['estimate']==.25 and result['ece']['estimate']==0
    for values in paired_report(plans,y,p,p).values():
        assert values['interval']['logloss']==dict(delta=0.,low=0.,high=0.)
    assert not improvement_supported(paired_report(plans,y,p,p))


def test_nested_samples_are_label_independent_nested_and_chronological():
    data=synthetic_examples(100)
    a=nested_sample(data,25);b=nested_sample(data,50)
    assert set(a.ids)<=set(b.ids) and np.all(np.diff(b.start)>=0)
    assert nested_sample(replace(data,y=1-data.y),25).ids==a.ids
    cal,val,meta=calibration_validation(data)
    assert cal.end.max()<val.start.min()
    assert not set(cal.ids)&set(val.ids)
    assert meta['boundary_ms']==val.start.min()


def test_variant_selection_is_predeclared_and_conservative_on_ties():
    baseline={'calibrated_engine':{'logloss':.69,'brier':.25}}
    assert select_variant(baseline,baseline)=='eu_only'
    assert select_variant(baseline,{'calibrated_engine':{'logloss':.68,'brier':.249}})=='all_regions'
    assert select_variant(baseline,{'calibrated_engine':{'logloss':.68,'brier':.251}})=='eu_only'


def test_full_transfer_pipeline_freezes_before_first_test_read_and_preserves_identical_test(tmp_path,monkeypatch):
    import src.ml.transfer_study as module
    games,_=dataset(tmp_path)
    # Different region players, same start times and labels. Players remain identifiers only.
    kr=games.with_columns(pl.col('match_id').str.replace('EUN1','KR'),('kr-'+pl.col('puuid')).alias('puuid'))
    mixed=tmp_path/'mixed.parquet';pl.concat([games,kr]).write_parquet(mixed)
    full=tmp_path/'all';eu=tmp_path/'eu'
    build_matrices(mixed,full,patch='16.22',test_not_before_ms=1)
    build_matrices(mixed,eu,patch='16.22',test_not_before_ms=1,matrix_platforms=['eun1','euw1'])
    features=pl.read_parquet(full/'evaluation_features.parquet')
    assert 'puuid' not in features.columns and 'player_key' not in features.columns
    players=pl.read_parquet(full/'evaluation_players.parquet')
    assert players['player_key'].str.len_chars().unique().to_list()==[64]
    original=module.load_examples;calls=[]
    def guarded(model,root,split,**kwargs):
        if split=='test':
            frozen=json.loads((full/'phase5/frozen_before_test.json').read_text())
            curves=json.loads((full/'phase5/learning_curves.json').read_text())
            assert frozen['selected_variant']==curves['selected_variant']
            assert len(curves['curves'])==8
        calls.append(split)
        return original(model,root,split,**kwargs)
    monkeypatch.setattr(module,'load_examples',guarded)
    report=train_transfer_study(full,eu,AppConfig(),progress=lambda _:None)
    assert calls[-2:]==['test','test'] and calls.count('test')==2
    assert report['actual_samples']['all_regions']['test_all']==8
    assert report['actual_samples']['all_regions']['test_eu']==4
    assert not report['ml_accepted'] and not report['dodge_accepted']
    assert set(report['variants'])=={'all_regions','eu_only'}
    assert not report['variants']['all_regions']['clusters']['player']['inference_reliable']
    before=len(calls);assert train_transfer_study(full,eu,AppConfig())==report;assert len(calls)==before
    changed=AppConfig();changed.ml.logistic_c=.1
    with pytest.raises(ValueError,match='already been consumed'):train_transfer_study(full,eu,changed)

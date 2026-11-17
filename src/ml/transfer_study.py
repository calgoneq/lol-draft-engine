"""Predeclared regional comparison, validation-only learning curves, then one fresh test.

See docs/phase5-40000-protocol.md. Never choose variants/hyperparameters on final test.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from src.common.config import CONFIG_DIR
from src.common.files import write_json
from src.engine.loaders import load_engine
from src.engine.math_model import COMPONENT_NAMES, sigmoid
from src.ml.calibrate_weights import train_weights, logits, fit_calibration, calibrated_logits
from src.ml.cluster_bootstrap import evaluation_bootstraps, paired_report, improvement_supported, ClusterBootstrap
from src.ml.dataset import load_examples, take_examples
from src.ml.features import engine_signature
from src.ml.metrics import metrics, dodge_gate
from src.ml.pipeline import set_setting
from src.ml.train_residual import train_residual


def eu(data):return take_examples(data,np.isin(data.platforms,('eun1','euw1')))


def calibration_validation(data):
    times=np.unique(data.start)
    boundary=times[len(times)//2]
    first=take_examples(data,(data.start<boundary)&(data.end<boundary))
    second=take_examples(data,data.start>=boundary)
    if not len(first.y) or not len(second.y):raise ValueError('Empty inner calibration/validation block')
    return first,second,dict(boundary_ms=int(boundary),purged=int(len(data.y)-len(first.y)-len(second.y)),
        calibration_n=len(first.y),validation_n=len(second.y))


def nested_sample(data,n):
    order=sorted(range(len(data.ids)),key=lambda i:hashlib.sha256(('curve-v1:'+data.ids[i]).encode()).digest())
    return take_examples(data,np.sort(order[:n]))


def fit_bundle(train,cal,config):
    if train.end.max()>=cal.start.min():raise ValueError('Training overlaps calibration')
    fit=train_weights(train,cal,c=config.ml.logistic_c)
    estimator,details=train_residual(train,c=config.ml.logistic_c,estimators=config.ml.residual_estimators)
    rescal=None
    if estimator is not None:
        delta=estimator.booster_.predict(cal.features,raw_score=True,num_threads=1)
        rescal=fit_calibration(logits(fit['effective'],cal.components)+delta,cal.y,c=config.ml.logistic_c)
    eu_train=eu(train)
    return dict(weights=fit,residual=estimator,residual_training=details,residual_calibration=rescal,
                constant_prior=float((eu_train.y.sum()+50)/(len(eu_train.y)+100)),training_n=len(train.y))


def predictions(bundle,model,data):
    z=logits(bundle['weights']['effective'],data.components)
    result=dict(constant_train_prior=np.full(len(data.y),bundle['constant_prior']),
                raw_engine=sigmoid(data.components.sum(axis=1)+model.data.side_bias),calibrated_engine=sigmoid(z))
    if bundle['residual'] is not None:
        delta=bundle['residual'].booster_.predict(data.features,raw_score=True,num_threads=1)
        result['residual_candidate']=sigmoid(calibrated_logits(bundle['residual_calibration'],z+delta))
    return result


def select_variant(eu_metrics,mixed_metrics):
    a=eu_metrics['calibrated_engine'];b=mixed_metrics['calibrated_engine']
    return 'all_regions' if b['logloss']<a['logloss'] and b['brier']<=a['brier'] else 'eu_only'


def engine_gate(results,n,max_ece):
    final=results['calibrated_engine']
    return bool(n>=500 and final['ece']<=max_ece and all(
        final[k]<=results[baseline][k] for k in ('logloss','brier') for baseline in ('raw_engine','constant_train_prior')))


def save_frozen(bundle,root):
    output=root/'phase5';output.mkdir(exist_ok=True)
    sha=None
    if bundle['residual'] is not None:
        path=output/'residual_candidate.txt';bundle['residual'].booster_.save_model(str(path))
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
    result={k:v for k,v in bundle.items() if k!='residual'}
    result['residual_sha256']=sha
    write_json(output/'weights.json',bundle['weights'])
    return result


def train_transfer_study(artifact_dir,eu_artifact_dir,config,*,update_settings=False,progress=print):
    roots={'all_regions':Path(artifact_dir),'eu_only':Path(eu_artifact_dir)}
    if roots['all_regions'].resolve()==roots['eu_only'].resolve():raise ValueError('Separate regional artifacts are required')
    models={name:load_engine(root,config,include_personal=False,enable_phase5=False) for name,root in roots.items()}
    splits={name:pl.read_parquet(root/'splits.parquet').sort('match_id') for name,root in roots.items()}
    if not splits['all_regions'].equals(splits['eu_only']):raise ValueError('Regional comparison requires identical global splits')
    policy=models['all_regions'].data.metadata['region_policy']
    floor=policy.get('test_not_before_ms')
    test_intervals=splits['all_regions'].filter((pl.col('split')=='test')&~pl.col('purged_overlap'))
    if floor is None or test_intervals['game_start_ms'].min()<floor:raise ValueError('A fresh-test floor after the previous evaluation is required')
    if models['all_regions'].data.metadata['region_policy'].get('matrix_platforms') is not None:
        raise ValueError('Mixed artifact must use all regions')
    if set(models['eu_only'].data.metadata['region_policy'].get('matrix_platforms') or [])!={'eun1','euw1'}:
        raise ValueError('EU control must have EU-only matrices')
    hashes={name:{file:hashlib.sha256((root/file).read_bytes()).hexdigest() for file in
        ('engine_cache.npz','evaluation_features.parquet','evaluation_players.parquet','splits.parquet')}
        for name,root in roots.items()}
    protocol=dict(version='phase5_transfer_v1',signatures={name:engine_signature(model) for name,model in models.items()},
        input_hashes=hashes,settings=config.ml.model_dump(exclude={'enabled','max_candidates'}),
        dodge_threshold=config.engine.dodge_warning_wr_threshold,fresh_test_floor_ms=floor,
        fractions=[.25,.5,.75,1.],sample='nested sha256 curve-v1 match IDs within weight_train',
        validation='second half of calibration EU; first half sigmoid calibration; overlap purge',
        variant_selection='mixed only if full-sample validation math logloss lower and Brier no higher; else EU',
        bootstrap=dict(repeats=2000,seed=16,player='connected components of all ten players',time_block_matches=40,
            min_clusters=20,max_cluster_share=.25,ci=.95),
        engine_gate='>=500 EU games; no worse than raw and constant EU prior on logloss/Brier; ECE<=configured',
        ml_gate='selected-before-test variant only; configured minimum gains; player/time upper CI<0; reliable clusters',
        scope='EU complete true-role global drafts; no private offsets or uncertain roles')
    fingerprint=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    output=roots['all_regions']/'phase5';output.mkdir(exist_ok=True)
    report_path=output/'report.json';pretest_path=output/'pretest_manifest.json'
    if report_path.exists():
        report=json.loads(report_path.read_text())
        if report.get('fingerprint')!=fingerprint:raise ValueError('This test has already been consumed; use a new untouched period')
        return report
    if pretest_path.exists() and json.loads(pretest_path.read_text()).get('fingerprint')!=fingerprint:
        raise ValueError('Protocol already frozen for this test')
    write_json(pretest_path,dict(protocol,fingerprint=fingerprint,created_at=datetime.now(timezone.utc).isoformat()))
    datasets={};inner={};curves=[];full_validation={};validation_predictions={}
    for name,root in roots.items():
        train=load_examples(models[name],root,'weight_train',regional_settings=config.ml)
        if name=='eu_only':train=eu(train)
        cal=load_examples(models[name],root,'calibration',regional_settings=config.ml)
        # Split by GLOBAL time first, then apply EU; cutoffs must match between arms.
        cal_fit,val,inner_meta=calibration_validation(cal)
        cal_fit=eu(cal_fit);val=eu(val);cal=eu(cal)
        if train.end.max()>=cal.start.min():raise ValueError('Chronological overlap')
        if val.players is None:raise ValueError('Missing evaluation-only player membership')
        datasets[name]=(train,cal,val);inner[name]=dict(inner_meta,eu_fit_n=len(cal_fit.y),eu_validation_n=len(val.y))
        if name=='eu_only' and val.ids!=datasets['all_regions'][2].ids:raise ValueError('Validation match IDs differ')
        plan=evaluation_bootstraps(val.players)
        for fraction in protocol['fractions']:
            sample=nested_sample(train,max(1,int(len(train.y)*fraction)))
            bundle=fit_bundle(sample,cal_fit,config);pred=predictions(bundle,models[name],val)
            row=dict(variant=name,fraction=fraction,training_n=len(sample.y),matrix_matches=models[name].data.metadata['region_policy']['matrix_matches'],
                residual_training_n=bundle['residual_training']['training_n'],validation_n=len(val.y),
                metrics={k:metrics(val.y,p) for k,p in pred.items()},
                uncertainty={k:plan['player'].metrics(val.y,p) for k,p in pred.items() if k in ('calibrated_engine','residual_candidate')},
                player_clusters=plan['player'].summary)
            curves.append(row)
            progress(f'Validation curve {name}: {len(sample.y)} training games, {len(val.y)} EU validation games.')
            if fraction==1.:
                full_validation[name]=row['metrics'];validation_predictions[name]=pred
    selected=select_variant(full_validation['eu_only'],full_validation['all_regions'])
    # Equal downstream training count control; no impact on the predeclared selection.
    train,cal,val=datasets['all_regions'];inner_fit,_val,_meta=calibration_validation(load_examples(models['all_regions'],roots['all_regions'],'calibration',regional_settings=config.ml))
    matched=fit_bundle(nested_sample(train,len(datasets['eu_only'][0].y)),eu(inner_fit),config)
    matched_pred=predictions(matched,models['all_regions'],val)
    matched_report=dict(training_n=matched['training_n'],metrics={k:metrics(val.y,p) for k,p in matched_pred.items()})
    plans=evaluation_bootstraps(val.players)
    validation_transfer=paired_report(plans,val.y,validation_predictions['eu_only']['calibrated_engine'],validation_predictions['all_regions']['calibrated_engine'])
    write_json(output/'learning_curves.json',dict(protocol=protocol,curves=curves,matched_count_control=matched_report,
        inner_split=inner,validation_transfer=validation_transfer,selected_variant=selected))
    progress(f'Variant frozen before test: {selected}. Calibrating final models on the full earlier EU calibration block.')
    bundles={name:fit_bundle(train,cal,config) for name,(train,cal,_) in datasets.items()}
    frozen={name:save_frozen(bundle,roots[name]) for name,bundle in bundles.items()}
    write_json(output/'frozen_before_test.json',dict(fingerprint=fingerprint,selected_variant=selected,models=frozen))
    # FIRST TEST-LABEL LOAD. Everything below is reporting/deploy gates; no tuning/selection.
    tests={name:load_examples(models[name],root,'test',regional_settings=config.ml) for name,root in roots.items()}
    if tests['all_regions'].ids!=tests['eu_only'].ids:raise ValueError('Test match IDs differ between variants')
    evaluated={};predicted={}
    for name,test in tests.items():
        if datasets[name][1].end.max()>=test.start.min():raise ValueError('Calibration/test overlap')
        eu_test=eu(test);pred=predictions(bundles[name],models[name],test);mask=np.isin(test.platforms,('eun1','euw1'))
        pred_eu={k:p[mask] for k,p in pred.items()};predicted[name]=pred_eu
        plans=evaluation_bootstraps(eu_test.players)
        scores={k:metrics(eu_test.y,p) for k,p in pred_eu.items()}
        paired=paired_report(plans,eu_test.y,pred_eu['calibrated_engine'],pred_eu['residual_candidate']) if 'residual_candidate' in pred_eu else None
        engine_ok=engine_gate(scores,len(eu_test.y),config.ml.max_ece)
        ml_ok=bool(name==selected and engine_ok and paired and
            improvement_supported(paired,config.ml.min_logloss_gain,config.ml.min_brier_gain) and scores['residual_candidate']['ece']<=config.ml.max_ece)
        deployed=pred_eu['residual_candidate'] if ml_ok else pred_eu['calibrated_engine']
        tail=dodge_gate(eu_test.y,deployed,threshold=config.engine.dodge_warning_wr_threshold,min_games=config.ml.min_dodge_tail_games)
        tail_mask=(deployed<config.engine.dodge_warning_wr_threshold)|(deployed>1-config.engine.dodge_warning_wr_threshold)
        if tail_mask.any():
            tail_plan=ClusterBootstrap(plans['player'].labels[tail_mask])
            outcomes=np.where(deployed<.5,eu_test.y,1-eu_test.y)[tail_mask]
            tail['player_clusters']=tail_plan.summary;tail['player_wr_ci']=tail_plan.interval(outcomes)[0]
            tail['accepted']=bool(tail['accepted'] and tail_plan.summary['inference_reliable'] and tail['player_wr_ci']['high']<config.engine.dodge_warning_wr_threshold)
        evaluated[name]=dict(eu_n=len(eu_test.y),metrics=scores,engine_accepted=engine_ok,ml_accepted=ml_ok,
            dodge_accepted=bool(name==selected and engine_ok and tail['accepted']),dodge_tail=tail,
            paired_residual_vs_engine=paired,clusters={k:p.summary for k,p in plans.items()},
            uncertainty={k:{method:plan.metrics(eu_test.y,p) for method,plan in plans.items()} for k,p in pred_eu.items()},
            pooled_metrics={k:metrics(test.y,p) for k,p in pred.items()},
            regional_metrics={platform:{k:metrics(test.y[test.platforms==platform],p[test.platforms==platform]) for k,p in pred.items()}
                for platform in sorted(set(test.platforms))})
        manifest=dict(schema_version=1,engine_signature=engine_signature(models[name]),components=list(COMPONENT_NAMES),
            **bundles[name]['weights']['effective'],available_after_ms=int(test.end.max())+1,
            engine_accepted=engine_ok,ml_accepted=ml_ok,dodge_accepted=evaluated[name]['dodge_accepted'],
            residual_features=test.feature_names,residual_sha256=frozen[name]['residual_sha256'],
            residual_calibration=bundles[name]['residual_calibration'],validation_scope=protocol['scope'],validated_platforms=['eun1','euw1'])
        if ml_ok:(roots[name]/'phase5/residual.txt').write_bytes((roots[name]/'phase5/residual_candidate.txt').read_bytes())
        write_json(roots[name]/'phase5/model.json',manifest)
    eu_test=eu(tests['all_regions']);plans=evaluation_bootstraps(eu_test.players)
    transfer={key:paired_report(plans,eu_test.y,predicted['eu_only'][key],predicted['all_regions'][key])
        for key in ('calibrated_engine','residual_candidate') if all(key in p for p in predicted.values())}
    chosen=evaluated[selected]
    report=dict(schema_version=2,fingerprint=fingerprint,protocol=protocol,selected_variant=selected,
        selected_artifact=str(roots[selected].resolve()),variants=evaluated,transfer_test=transfer,
        metrics=chosen['metrics'],engine_accepted=chosen['engine_accepted'],ml_accepted=chosen['ml_accepted'],
        dodge_accepted=chosen['dodge_accepted'],paired_residual_vs_engine=chosen['paired_residual_vs_engine'],dodge_tail=chosen['dodge_tail'],
        actual_samples={name:dict(weight_train=len(datasets[name][0].y),calibration_eu=len(datasets[name][1].y),
            test_all=len(tests[name].y),test_eu=evaluated[name]['eu_n'],excluded_test=tests[name].excluded,
            residual_training=bundles[name]['residual_training']['training_n']) for name in roots},
        learning_curves_file='learning_curves.json',created_at=datetime.now(timezone.utc).isoformat(),
        limitations=['Connected-player clusters can collapse to a giant component; then CI is diagnostic only and cannot pass ML',
            'Bootstrap conditions on fitted models, not retraining variability; residual dependencies outside observed players/time may remain',
            'Learning curves vary downstream training data with fixed, region-specific older matrices',
            'Test used once for frozen gates, no selecting better variant after viewing test',
            'Global validation excludes private offsets, partial drafts and inferred enemy roles'])
    write_json(report_path,report)
    write_json(roots['eu_only']/'phase5/report.json',report)
    if update_settings:
        path=CONFIG_DIR/'settings.toml';text=path.read_text()
        text=set_setting(text,'ml','enabled',report['ml_accepted']);text=set_setting(text,'engine','dodge_enabled',report['dodge_accepted'])
        path.write_text(text)
    return report

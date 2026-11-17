"""Freeze training/calibration choices, evaluate the held-out block once, publish gated artifacts."""
from datetime import datetime, timezone
import hashlib
import json
import re

import numpy as np

from src.common.config import CONFIG_DIR
from src.common.files import write_json
from src.engine.loaders import load_engine
from src.engine.math_model import COMPONENT_NAMES, sigmoid
from src.ml.calibrate_weights import train_weights, logits, fit_calibration, calibrated_logits, calibration_mask
from src.ml.dataset import load_examples
from src.ml.features import engine_signature
from src.ml.metrics import metrics, paired_block_interval, dodge_gate
from src.ml.train_residual import train_residual


def set_setting(text,section,key,value):
    pattern=rf'(?ms)(^\[{re.escape(section)}\]\n)(.*?)(?=^\[|\Z)'
    def replace(match):
        body,count=re.subn(rf'(?m)^{re.escape(key)}\s*=.*$',f'{key} = {str(value).lower()}',match[2])
        if count!=1:raise ValueError('Expected exactly one configuration key: '+key)
        return match[1]+body
    updated,count=re.subn(pattern,replace,text)
    if count!=1:raise ValueError('Unknown configuration section')
    return updated


def train_phase5(artifact_dir,config,*,update_settings=False):
    model=load_engine(artifact_dir,config,include_personal=False,enable_phase5=False)
    signature=engine_signature(model)
    output=artifact_dir/'phase5';output.mkdir(exist_ok=True)
    settings=config.ml.model_dump(exclude={'enabled','max_candidates'})
    regional=bool(model.data.metadata.get('region_policy'))
    if not regional:
        settings={k:v for k,v in settings.items() if not k.startswith('region_weight_')}
    protocol=dict(engine_signature=signature,settings=settings,dodge_threshold=config.engine.dodge_warning_wr_threshold,
                  protocol='phase5_regions_v2' if regional else 'phase5_v1',test_min_games=500,ci='paired chronological 40-match block bootstrap, 1000 draws',
                  scope=('EU complete known-role drafts; region-weighted training; private offsets and partial drafts not certified' if regional else
                         'complete known-role global drafts; private offsets and partial drafts not certified'))
    if regional:protocol['region_policy']=model.data.metadata['region_policy']
    fingerprint=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    report_path=output/'report.json';pretest_path=output/'pretest_manifest.json'
    if report_path.exists():
        old=json.loads(report_path.read_text())
        if old['fingerprint']!=fingerprint:
            raise ValueError('This held-out test has already been evaluated with another protocol. Collect a new untouched test block before retuning.')
        return old
    if pretest_path.exists() and json.loads(pretest_path.read_text())['fingerprint']!=fingerprint:
        raise ValueError('Training protocol already frozen for this test block')
    write_json(pretest_path,dict(protocol,fingerprint=fingerprint,created_at=datetime.now(timezone.utc).isoformat()))
    train=load_examples(model,artifact_dir,'weight_train',regional_settings=config.ml if regional else None)
    cal=load_examples(model,artifact_dir,'calibration',regional_settings=config.ml if regional else None)
    if train.end.max()>=cal.start.min():raise ValueError('Training/calibration boundary overlap')
    fitted=train_weights(train,cal,c=config.ml.logistic_c)
    write_json(output/'weights.json',fitted)
    residual,residual_training=train_residual(train,c=config.ml.logistic_c,estimators=config.ml.residual_estimators)
    rescal=None;residual_hash=None
    if residual is not None:
        candidate=output/'residual_candidate.txt'
        residual.booster_.save_model(str(candidate))
        residual_hash=hashlib.sha256(candidate.read_bytes()).hexdigest()
        cal_delta=residual.booster_.predict(cal.features,raw_score=True,num_threads=1)
        mask=calibration_mask(cal) if regional else np.ones(len(cal.y),dtype=bool)
        rescal=fit_calibration((logits(fitted['effective'],cal.components)+cal_delta)[mask],cal.y[mask],c=config.ml.logistic_c)
    frozen=dict(fingerprint=fingerprint,weights=fitted,residual_calibration=rescal,
                residual_sha256=residual_hash,residual_training=residual_training)
    write_json(output/'frozen_before_test.json',frozen)
    # No test labels have been loaded above this point. No tuning below this point.
    test=load_examples(model,artifact_dir,'test',regional_settings=config.ml if regional else None)
    if cal.end.max()>=test.start.min():raise ValueError('Calibration/test boundary overlap')
    raw=sigmoid(test.components.sum(axis=1)+model.data.side_bias)
    engine_z=logits(fitted['effective'],test.components);engine=sigmoid(engine_z)
    baseline=np.full(len(test.y),(train.y.sum()+50)/(len(train.y)+100))
    results={name:metrics(test.y,p) for name,p in [('constant_train_prior',baseline),('raw_engine',raw),('calibrated_engine',engine)]}
    # Deployment is for EUNE/EUW: gates use only EU test matches; pooled metrics stay diagnostic.
    gate=np.isin(test.platforms,('eun1','euw1')) if regional else np.ones(len(test.y),dtype=bool)
    gate_results={name:metrics(test.y[gate],p[gate]) for name,p in [('raw_engine',raw),('calibrated_engine',engine)]} if gate.any() else {}
    engine_accepted=(int(gate.sum())>=500 and gate_results['calibrated_engine']['logloss']<=gate_results['raw_engine']['logloss']
                     and gate_results['calibrated_engine']['brier']<=gate_results['raw_engine']['brier']
                     and gate_results['calibrated_engine']['ece']<=config.ml.max_ece)
    ml_accepted=False;interval=None;combined=None
    if residual is not None:
        delta=residual.booster_.predict(test.features,raw_score=True,num_threads=1)
        combined=sigmoid(calibrated_logits(rescal,engine_z+delta))
        results['residual_candidate']=metrics(test.y,combined)
        interval=paired_block_interval(test.y[gate],engine[gate],combined[gate]) if gate.any() else None
        ml_accepted=bool(engine_accepted and
            interval['logloss']['delta']<=-config.ml.min_logloss_gain and interval['brier']['delta']<=-config.ml.min_brier_gain
            and interval['logloss']['high']<0 and interval['brier']['high']<0
            and metrics(test.y[gate],combined[gate])['ece']<=config.ml.max_ece)
    deployed=combined if ml_accepted else engine
    tail=dodge_gate(test.y[gate],deployed[gate],threshold=config.engine.dodge_warning_wr_threshold,min_games=config.ml.min_dodge_tail_games)
    manifest=dict(schema_version=1,engine_signature=signature,components=list(COMPONENT_NAMES),
        **fitted['effective'],available_after_ms=int(test.end.max())+1,engine_accepted=bool(engine_accepted),
        ml_accepted=ml_accepted,dodge_accepted=bool(engine_accepted and tail['accepted']),
        residual_features=train.feature_names,residual_sha256=residual_hash,residual_calibration=rescal,
        validation_scope=protocol['scope'],validated_platforms=['eun1','euw1'] if regional else None)
    if ml_accepted:
        (output/'residual.txt').write_bytes((output/'residual_candidate.txt').read_bytes())
    regional_metrics={p:{name:metrics(test.y[test.platforms==p],pred[test.platforms==p])
        for name,pred in [('calibrated_engine',engine)]+([('residual_candidate',combined)] if combined is not None else [])}
        for p in sorted(set(test.platforms))} if test.platforms is not None else {}
    report=dict(schema_version=1,regional_metrics=regional_metrics,deployment_gate_n=int(gate.sum()),
        deployment_region='EU' if regional else 'legacy',deployment_metrics=gate_results,fingerprint=fingerprint,protocol=protocol,metrics=results,
        actual_samples={name:dict(n=len(data.y),excluded_incomplete_roles=data.excluded) for name,data in [('weight_train',train),('calibration',cal),('test',test)]},
        residual_training=residual_training,paired_residual_vs_engine=interval,dodge_tail=tail,
        engine_accepted=manifest['engine_accepted'],ml_accepted=ml_accepted,dodge_accepted=manifest['dodge_accepted'],
        removed_components=fitted['removed_components'],effective_weights=fitted['effective'],
        created_at=datetime.now(timezone.utc).isoformat(),
        limitations=['Test used once for predeclared deploy gate, not tuning; new experiments need a fresh final test',
            'Validation uses complete true teamPosition lineups; uncertain enemy roles and partial drafts are out of scope',
            'Personal offsets are excluded from global validation; never load present-day private history into historical features',
            'Niche estimates are observational; aggregate support penalty is not a draft probability confidence interval',
            'Block bootstrap does not eliminate all repeated-player or cohort-selection dependence'])
    write_json(output/'model.json',manifest);write_json(report_path,report)
    if update_settings:
        path=CONFIG_DIR/'settings.toml';text=path.read_text()
        text=set_setting(text,'ml','enabled',ml_accepted)
        text=set_setting(text,'engine','dodge_enabled',manifest['dodge_accepted'])
        path.write_text(text)
    return report

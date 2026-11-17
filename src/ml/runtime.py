"""Verified model loading and one-batch residual inference; no pandas/Polars in live path."""
import hashlib
import json
from time import perf_counter

import numpy as np

from src.engine.math_model import sigmoid, COMPONENT_NAMES
from src.ml.features import engine_signature, aggregate_features


class ResidualRuntime:
    def __init__(self,booster,feature_names,*,scale=1.,intercept=0.,max_candidates=15):
        self.booster=booster;self.feature_names=feature_names
        self.scale=scale;self.intercept=intercept;self.max_candidates=max_candidates

    def predict(self,model,own,enemy,base_logits,side):
        start=perf_counter()
        blue,red=(own,enemy) if side==1 else (enemy,own)
        features,names=aggregate_features(model,blue,red)
        if names!=self.feature_names:raise ValueError('Residual feature contract mismatch')
        # Booster raw output excludes init_score. Add it explicitly, once, at inference.
        residual=self.booster.predict(features,raw_score=True,num_threads=1)
        blue_logits=side*np.asarray(base_logits)
        final=side*(self.scale*(blue_logits+residual)+self.intercept)
        return final,1000*(perf_counter()-start)


def attach_phase5(model,artifact_dir,config,as_of_ms):
    path=artifact_dir/'phase5'/'model.json'
    if not path.exists():return
    manifest=json.loads(path.read_text())
    if manifest['engine_signature']!=engine_signature(model):
        model.data.metadata['phase5_status']='stale_model_disabled'
        return
    if manifest['available_after_ms']>as_of_ms:
        model.data.metadata['phase5_status']='future_model_disabled'
        return
    model.data.metadata['phase5_status']='validated' if manifest['engine_accepted'] else 'quality_gate_failed'
    platforms=manifest.get('validated_platforms')
    in_region=not platforms or config.league.platform in platforms
    model.data.metadata['calibrated']=bool(manifest['engine_accepted'] and in_region)
    if not in_region:model.data.metadata['phase5_status']='outside_validated_region'
    model.data.metadata['dodge_validated']=bool(manifest['dodge_accepted'] and in_region)
    if not manifest['engine_accepted']:return
    if manifest['components']!=list(COMPONENT_NAMES):raise ValueError('Calibration feature contract mismatch')
    coeff=np.asarray(manifest['coefficients'],float)
    if coeff.shape!=(len(COMPONENT_NAMES),) or not np.isfinite(coeff).all() or (coeff<0).any():
        raise ValueError('Invalid calibrated coefficients')
    model.scoring_coefficients=coeff
    model.blue_intercept=float(manifest['intercept'])
    if not np.isfinite(model.blue_intercept):raise ValueError('Invalid calibrated intercept')
    if config.ml.enabled and manifest['ml_accepted'] and in_region:
        from lightgbm import Booster
        residual_path=path.parent/'residual.txt'
        if hashlib.sha256(residual_path.read_bytes()).hexdigest()!=manifest['residual_sha256']:
            raise ValueError('Residual model hash mismatch')
        model.ml_runtime=ResidualRuntime(Booster(model_file=str(residual_path)),manifest['residual_features'],
            scale=manifest['residual_calibration']['scale'],intercept=manifest['residual_calibration']['intercept'],
            max_candidates=config.ml.max_candidates)

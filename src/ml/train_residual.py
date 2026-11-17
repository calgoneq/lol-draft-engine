"""Regularized binary boosting on Polars with strictly historical OOF init_score."""
import numpy as np
import polars as pl
from lightgbm import LGBMClassifier

from src.ml.calibrate_weights import chronological_oof_logits


def train_residual(train,*,c=1.,estimators=60):
    initial,folds=chronological_oof_logits(train,c=c)
    mask=np.isfinite(initial)
    if mask.sum()<400:return None,dict(training_n=int(mask.sum()),folds=folds,reason='insufficient_oof_history')
    model=LGBMClassifier(objective='binary',n_estimators=estimators,learning_rate=.025,
        num_leaves=7,max_depth=3,min_child_samples=150,min_split_gain=.1,
        reg_alpha=2.,reg_lambda=25.,subsample=.8,subsample_freq=1,colsample_bytree=.75,
        n_jobs=1,random_state=16,deterministic=True,force_col_wise=True,verbosity=-1)
    frame=pl.DataFrame(train.features[mask],schema=train.feature_names,orient='row')
    weights=getattr(train,'sample_weight',None)
    selected=None if weights is None else weights[mask]/weights[mask].mean()
    model.fit(frame,train.y[mask],init_score=initial[mask],sample_weight=selected)
    return model,dict(training_n=int(mask.sum()),folds=folds,parameters=model.get_params(),
                      init_score='chronological calibrated OOF logits; no calibration/test labels')

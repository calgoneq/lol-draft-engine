"""Sign-checked L2 logistic weights plus a separate chronological sigmoid calibration."""
import numpy as np
from sklearn.linear_model import LogisticRegression

from src.engine.math_model import COMPONENT_NAMES, logit, sigmoid


def fit_positive_logistic(x,y,*,c=1.,sample_weight=None):
    """Refit after removing negative-sign features; never clip coefficients after fitting."""
    x=np.asarray(x,float);y=np.asarray(y,float)
    if x.ndim!=2 or len(x)!=len(y) or not len(y) or not np.isfinite(x).all():
        raise ValueError('Invalid logistic training data')
    w=np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight,float)
    if w.shape!=y.shape or not np.isfinite(w).all() or (w<=0).any():raise ValueError('Invalid regional sample weights')
    w=w/w.mean()  # Each chronological fit normalizes its own weights, never future folds.
    scales=np.sqrt(np.average((x-np.average(x,axis=0,weights=w))**2,axis=0,weights=w));active=np.flatnonzero(scales>1e-10).tolist();removed=[]
    if len(np.unique(y))<2:
        return dict(coefficients=np.zeros(x.shape[1]).tolist(),intercept=float(logit(((w*y).sum()+.5)/(w.sum()+1))),removed=list(range(x.shape[1])))
    while True:
        design=x[:,active]/scales[active] if active else np.zeros((len(x),1))
        lr=LogisticRegression(l1_ratio=0,C=c,solver='lbfgs',max_iter=2000,tol=1e-8,random_state=16).fit(design,y,sample_weight=w)
        negative=[active[i] for i,v in enumerate(lr.coef_[0]) if v<0] if active else []
        if not negative:break
        removed.extend(negative);active=[i for i in active if i not in negative]
    coefficients=np.zeros(x.shape[1])
    if active:coefficients[active]=lr.coef_[0]/scales[active]
    return dict(coefficients=coefficients.tolist(),intercept=float(lr.intercept_[0]),removed=removed)


def logits(fit,x):
    return np.asarray(x)@np.array(fit['coefficients'])+fit['intercept']


def fit_calibration(z,y,*,c=1.,sample_weight=None):
    fit=fit_positive_logistic(np.asarray(z)[:,None],y,c=c,sample_weight=sample_weight)
    return dict(scale=fit['coefficients'][0],intercept=fit['intercept'])


def calibrated_logits(cal,z):
    return cal['scale']*np.asarray(z)+cal['intercept']


def calibration_mask(data):
    platforms=getattr(data,'platforms',None)
    if platforms is None:return np.ones(len(data.y),dtype=bool)
    eu=np.isin(platforms,('eun1','euw1'))
    return eu if eu.any() else np.ones(len(data.y),dtype=bool)


def train_weights(train,calibration,*,c=1.):
    fit=fit_positive_logistic(train.components,train.y,c=c,sample_weight=getattr(train,'sample_weight',None))
    mask=calibration_mask(calibration)
    calibrator=fit_calibration(logits(fit,calibration.components[mask]),calibration.y[mask],c=c)
    effective=dict(coefficients=(np.array(fit['coefficients'])*calibrator['scale']).tolist(),
                   intercept=fit['intercept']*calibrator['scale']+calibrator['intercept'])
    return dict(raw=fit,calibration=calibrator,effective=effective,
                removed_components=[COMPONENT_NAMES[i] for i in fit['removed']])


def chronological_oof_logits(train,*,c=1.):
    """Each residual target gets an init_score fitted and calibrated only on earlier games."""
    n=len(train.y);result=np.full(n,np.nan);folds=[]
    boundaries=[int(n*f) for f in (.25,.5,.75,1.)]
    for start,stop in zip(boundaries[:-1],boundaries[1:]):
        prediction_start=train.start[start]
        prefix=np.flatnonzero((np.arange(n)<start)&(train.end<prediction_start))
        if len(prefix)<40:continue
        calibration_start=train.start[prefix[int(len(prefix)*.8)]]
        fitting=prefix[(train.start[prefix]<calibration_start)&(train.end[prefix]<calibration_start)]
        calibrating=prefix[train.start[prefix]>=calibration_start]
        predicting=np.arange(start,stop)
        # Equal timestamps belong to the later block; purge all crossing observations.
        predicting=predicting[train.start[predicting]>=prediction_start]
        if len(fitting)<20 or len(calibrating)<10:continue
        weights=getattr(train,'sample_weight',None)
        fit=fit_positive_logistic(train.components[fitting],train.y[fitting],c=c,sample_weight=None if weights is None else weights[fitting])
        calibrating=calibrating[calibration_mask(train)[calibrating]]
        if len(calibrating)<10:continue
        cal=fit_calibration(logits(fit,train.components[calibrating]),train.y[calibrating],c=c)
        result[predicting]=calibrated_logits(cal,logits(fit,train.components[predicting]))
        folds.append(dict(fit_n=len(fitting),calibration_n=len(calibrating),prediction_n=len(predicting),
                          fit_end_ms=int(train.end[fitting].max()),calibration_start_ms=int(calibration_start),
                          calibration_end_ms=int(train.end[calibrating].max()),prediction_start_ms=int(prediction_start)))
    return result,folds

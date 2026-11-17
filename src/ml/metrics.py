"""Match-level evaluation and predeclared conservative deployment gates."""
import numpy as np


def losses(y,p):
    y=np.asarray(y);p=np.clip(p,1e-12,1-1e-12)
    return -(y*np.log(p)+(1-y)*np.log1p(-p)),(p-y)**2


def metrics(y,p):
    y=np.asarray(y);p=np.asarray(p);ll,brier=losses(y,p)
    bins=[];ece=0.
    assignment=np.minimum((p*10).astype(int),9)
    for i in range(10):
        mask=assignment==i;n=int(mask.sum())
        prediction=float(p[mask].mean()) if n else None;observed=float(y[mask].mean()) if n else None
        if n:ece+=n/len(y)*abs(prediction-observed)
        bins.append(dict(bin=i,n=n,predicted=prediction,observed=observed))
    return dict(n=len(y),logloss=float(ll.mean()),brier=float(brier.mean()),ece=float(ece),reliability=bins)


def paired_block_interval(y,base,candidate,*,repeats=1000,block_size=40):
    """Paired chronological block bootstrap, preserving nearby-game dependence."""
    a=losses(y,base);b=losses(y,candidate);delta=np.column_stack([b[i]-a[i] for i in range(2)])
    blocks=[np.arange(i,min(i+block_size,len(y))) for i in range(0,len(y),block_size)]
    rng=np.random.default_rng(16);values=[]
    for _ in range(repeats):
        selected=np.concatenate([blocks[i] for i in rng.integers(len(blocks),size=len(blocks))])
        values.append(delta[selected].mean(axis=0))
    limits=np.quantile(values,[.025,.975],axis=0)
    return {name:dict(delta=float(delta[:,i].mean()),low=float(limits[0,i]),high=float(limits[1,i]))
            for i,name in enumerate(('logloss','brier'))}


def dodge_gate(y,p,*,threshold=.38,min_games=100):
    p=np.asarray(p);y=np.asarray(y)
    mask=(p<threshold)|(p>1-threshold)
    low=np.minimum(p,1-p)[mask];outcomes=np.where(p<.5,y,1-y)[mask]
    n=len(low)
    if not n:return dict(accepted=False,n=0,reason='no_predictions_in_dodge_tail')
    mean=float(outcomes.mean());expected=float(low.mean());z=1.96
    upper=(mean+z*z/(2*n)+z*np.sqrt(mean*(1-mean)/n+z*z/(4*n*n)))/(1+z*z/n)
    accepted=n>=min_games and abs(mean-expected)<=.04 and upper<threshold
    return dict(accepted=bool(accepted),n=n,predicted=expected,observed=mean,wilson_upper=float(upper),
                reason='tail_supported' if accepted else 'insufficient_tail_support_or_calibration')

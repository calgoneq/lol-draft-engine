"""Whole connected-player clusters, with an explicit guard against degenerate inference.

A match belongs to ONE component, irrespective of which role/team a returning player
occupied. No arbitrary primary player or independent participant-row resampling.
Intervals condition on the fitted models; they do not include training variability.
"""
import numpy as np

from src.ml.metrics import losses, metrics


def player_components(players):
    players=np.asarray(players)
    if players.ndim!=2 or players.shape[1]!=10 or not len(players):
        raise ValueError('Expected ten evaluation-only player keys per match')
    if any(len(set(row))!=10 or any(not str(p) for p in row) for row in players):
        raise ValueError('Missing or repeated player within a match')
    parents=list(range(len(players)));seen={}
    def root(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]];i=parents[i]
        return i
    for i,row in enumerate(players):
        for player in row:
            if player in seen:
                a,b=root(i),root(seen[player]);parents[max(a,b)]=min(a,b)
            else:seen[player]=i
    _,labels=np.unique([root(i) for i in range(len(players))],return_inverse=True)
    return labels


class ClusterBootstrap:
    def __init__(self,labels,*,repeats=2000,seed=16,min_clusters=20,max_share=.25):
        labels=np.asarray(labels)
        if labels.ndim!=1 or not len(labels):raise ValueError('Empty cluster membership')
        _,self.labels=np.unique(labels,return_inverse=True)
        self.sizes=np.bincount(self.labels);g=len(self.sizes);n=len(labels)
        self.summary=dict(matches=n,clusters=g,largest_cluster=int(self.sizes.max()),
            largest_share=float(self.sizes.max()/n),effective_clusters=float(n*n/np.square(self.sizes).sum()),
            inference_reliable=bool(g>=min_clusters and self.sizes.max()/n<=max_share),
            repeats=repeats,seed=seed,min_clusters=min_clusters,max_cluster_share=max_share)
        self.multiplicity=np.random.default_rng(seed).multinomial(g,np.full(g,1/g),size=repeats)
        self.denominator=self.multiplicity@self.sizes

    def means(self,values):
        values=np.asarray(values,float)
        if values.ndim==1:values=values[:,None]
        if len(values)!=len(self.labels):raise ValueError('Cluster/observation length mismatch')
        sums=np.zeros((len(self.sizes),values.shape[1]))
        np.add.at(sums,self.labels,values)
        return (self.multiplicity@sums)/self.denominator[:,None]

    def interval(self,values):
        values=np.asarray(values,float);samples=self.means(values)
        lower,upper=np.quantile(samples,[.025,.975],axis=0)
        return [dict(estimate=float(np.mean(values,axis=0).reshape(-1)[i]),low=float(lower[i]),high=float(upper[i]))
                for i in range(samples.shape[1])]

    def metrics(self,y,p):
        y=np.asarray(y);p=np.asarray(p);ll,brier=losses(y,p)
        bins=np.minimum((p*10).astype(int),9)
        errors=np.zeros((len(y),10));errors[np.arange(len(y)),bins]=p-y
        means=self.means(np.column_stack([ll,brier,errors]))
        draws=np.column_stack([means[:,:2],np.abs(means[:,2:]).sum(axis=1)])
        bounds=np.quantile(draws,[.025,.975],axis=0);point=metrics(y,p)
        return {name:dict(estimate=point[name],low=float(bounds[0,i]),high=float(bounds[1,i]))
                for i,name in enumerate(('logloss','brier','ece'))}

    def paired(self,y,base,candidate):
        a=losses(y,base);b=losses(y,candidate)
        values=np.column_stack([b[i]-a[i] for i in range(2)])
        intervals=self.interval(values)
        return {name:dict(delta=row['estimate'],low=row['low'],high=row['high'])
                for name,row in zip(('logloss','brier'),intervals)}


def evaluation_bootstraps(players,*,repeats=2000):
    return dict(player=ClusterBootstrap(player_components(players),repeats=repeats),
                time=ClusterBootstrap(np.arange(len(players))//40,repeats=repeats))


def paired_report(plans,y,base,candidate):
    return {name:dict(clusters=plan.summary,interval=plan.paired(y,base,candidate)) for name,plan in plans.items()}


def improvement_supported(report,min_logloss=.001,min_brier=.0005):
    for method in ('player','time'):
        result=report[method]
        if not result['clusters']['inference_reliable']:return False
        for key,minimum in (('logloss',min_logloss),('brier',min_brier)):
            row=result['interval'][key]
            if row['delta']>-minimum or row['high']>=0:return False
    return True

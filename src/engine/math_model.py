"""NumPy-only log-odds model, weighted personal Bayes and exact attributions."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from math import factorial

import numpy as np

COMPONENT_NAMES=('base','ally','opposition','damage','cc','archetype','spike')


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-60,60)))


def logit(p):
    p=np.clip(p,1e-6,1-1e-6)
    return np.log(p/(1-p))


def hierarchical_strength(n_master, p_master, p_diamond, p_previous, *, n_diamond,
                          k1_cap=50., k0=100., baseline=.5, k2=0., gamma=1., n_unknown=0., p_unknown=.5):
    n,pm,pd,pp,g,nd,nu,pu,b=np.broadcast_arrays(*[np.asarray(x,dtype=float) for x in
        (n_master,p_master,p_diamond,p_previous,gamma,n_diamond,n_unknown,p_unknown,baseline)])
    if any(np.any(x<0) for x in (n,nd,nu)) or min(k0,k1_cap,k2)<0 or np.any((g<0)|(g>1)):
        raise ValueError('Invalid prior mass')
    if not all(np.isfinite(x).all() for x in (n,pm,pd,pp,g,nd,nu,pu,b,k0,k1_cap,k2)) or any(np.any((x<0)|(x>1)) for x in (pm,pd,pp,pu,b)):
        raise ValueError('Invalid hierarchy probabilities')
    diamond_mass=np.minimum(nd,k1_cap)
    denominator=n+nu+diamond_mass+k0+k2*g
    return np.divide(n*pm+nu*pu+diamond_mass*pd+k0*b+k2*g*pp,denominator,out=b.copy(),where=denominator>0)


@dataclass
class EngineData:
    champion_ids: np.ndarray
    base: np.ndarray  # Node zero is absent; all other nodes are champion_index * 5 + role + 1.
    counts: np.ndarray
    role_priors: np.ndarray
    composition: np.ndarray  # AD, AP, true, CC, engage, disengage, frontline, waveclear, range.
    opponent: np.ndarray
    ally: np.ndarray
    gd15: np.ndarray
    early_late: np.ndarray
    otp: np.ndarray
    ban_rates: np.ndarray
    side_bias: float = 0.
    metadata: dict = field(default_factory=dict)
    difficulty: np.ndarray | None = None
    otp_n: np.ndarray | None = None
    master_counts: np.ndarray | None = None
    gd15_n: np.ndarray | None = None
    gd15_std: np.ndarray | None = None
    base_std: np.ndarray | None = None
    popularity_counts: np.ndarray | None = None

    def __post_init__(self):
        self.champion_index={int(c):i for i,c in enumerate(self.champion_ids)}
        if self.difficulty is None:self.difficulty=np.full(len(self.base),np.nan)
        if self.otp_n is None:self.otp_n=np.zeros((len(self.base),2))
        if self.master_counts is None:self.master_counts=np.zeros(len(self.base))
        if self.gd15_n is None:self.gd15_n=np.zeros(len(self.base),dtype=int)
        if self.gd15_std is None:self.gd15_std=np.full(len(self.base),np.nan)
        if self.popularity_counts is None:self.popularity_counts=self.counts
        if self.base_std is None:self.base_std=np.sqrt(.25/(self.counts+101))

    def node(self, champion: int, role: int) -> int:
        index=self.champion_index.get(int(champion))
        return 0 if index is None or champion<=0 else 1+5*index+int(role)

    def champion(self,node):
        return int(self.champion_ids[(node-1)//5]) if node else 0

    def demand(self,role):
        count=self.popularity_counts[1:].reshape(-1,5)[:,role]
        weight=count/np.maximum(1-self.ban_rates,0.05)
        return weight/weight.sum() if weight.sum()>0 else np.full(len(count),1/len(count))


@dataclass
class PersonalBayes:
    champion_offset: np.ndarray
    matchup_residual: np.ndarray
    summary: dict

    @classmethod
    def from_rows(cls, rows, data: EngineData, *, as_of_ms: int, half_life_days=45., max_history_days=90,
                  tau_champion=50., tau_matchup=80., resets=None, patch_weights=None, role_pairs=None):
        if min(half_life_days,max_history_days,tau_champion,tau_matchup)<=0: raise ValueError('History parameters must be positive')
        resets=resets or {}; patch_weights=patch_weights or {}
        role_pairs=ModelWeights().role_pairs if role_pairs is None else np.asarray(role_pairs,dtype=float)
        if role_pairs.shape!=(5,5) or not np.isfinite(role_pairs).all() or not np.allclose(role_pairs,role_pairs.T):
            raise ValueError('Role-pair weights must be finite symmetric 5x5')
        groups={}; pairs={}; patches=set(); accepted=0; weights_all=[]
        roles={'TOP':0,'JUNGLE':1,'MIDDLE':2,'BOTTOM':3,'UTILITY':4}
        seen=set()
        for r in rows:
            key=(r['match_id'],r.get('puuid'))
            if key in seen: continue
            seen.add(key)
            role=roles.get(r.get('role')); age=(as_of_ms-r['game_start_ms'])/86400000
            if role is None or not 0<=age<=max_history_days or r['game_end_ms']>=as_of_ms: continue
            if r['game_start_ms']<resets.get(int(r['champion_id']),0): continue
            compatibility=float(patch_weights.get(r['patch'],1.))
            if not 0<=compatibility<=1: raise ValueError('Patch compatibility weight must be in [0,1]')
            w=2**(-age/half_life_days)*compatibility
            if w<=0: continue
            node=data.node(r['champion_id'],role)
            if not node: continue
            accepted+=1; patches.add(r['patch']);weights_all.append(w)
            groups.setdefault(node,[]).append((w,float(r['win'])))
            enemy=data.node(r.get('enemy_champion_id') or 0,role)
            if enemy and r.get('role_reliable',True): pairs.setdefault((node,enemy),[]).append((w,float(r['win'])))
        offsets=np.zeros(len(data.base)); residual=np.zeros_like(data.opponent); stats={}
        for node, sample in groups.items():
            weights,outcomes=np.asarray(sample).T; mass=weights.sum();prior=float(sigmoid(data.base[node]))
            posterior=(weights@outcomes+tau_champion*prior)/(mass+tau_champion)
            offsets[node]=logit(posterior)-logit(prior)
            stats[str(node)]={'N':len(sample),'W':float(mass),'n_eff':float(mass**2/(weights@weights)),
                              'posterior_mean':float(posterior),'offset_logit':float(offsets[node])}
        for (node,enemy),sample in pairs.items():
            weights,outcomes=np.asarray(sample).T
            role=(node-1)%5
            prior=float(sigmoid(data.base[node]-data.base[enemy]
                +role_pairs[role,role]*data.opponent[node,enemy]+offsets[node]))
            posterior=(weights@outcomes+tau_matchup*prior)/(weights.sum()+tau_matchup)
            residual[node,enemy]=logit(posterior)-logit(prior)
        w=np.asarray(weights_all)
        return cls(offsets,residual,dict(games_used=accepted,patches=sorted(patches),W=float(w.sum()),
            n_eff=float(w.sum()**2/(w@w)) if len(w) else 0.,as_of_ms=as_of_ms,half_life_days=half_life_days,
            groups=stats,role_pair_diagonal=np.diag(role_pairs).tolist(),
            baseline='champion_role_prior; full historical draft residual calibration belongs to Phase 5'))


@dataclass
class ModelWeights:
    damage_skew: float = 1.
    cc_deficit: float = .08
    archetype: float = .08
    spike_trap: float = 0.  # Conditional duration WR requires validation before affecting a draft.
    cc_target: float = 2.
    role_pairs: np.ndarray = field(default_factory=lambda: np.eye(5)*.85+np.full((5,5),.15))


@lru_cache(maxsize=3)
def coalitions(n):
    ids=np.arange(1<<n)
    return ((ids[:,None]>>np.arange(n))&1).astype(bool)


@lru_cache(maxsize=3)
def _shapley_terms(n):
    masks=coalitions(n)
    sizes=masks.sum(axis=1)
    factors=np.array([factorial(k)*factorial(n-k-1)/factorial(n) for k in range(n)])
    return [(np.flatnonzero(~masks[:,i]),factors[sizes[~masks[:,i]]]) for i in range(n)]


def shapley_values(values, n):
    """Exact Shapley of a specified n-player characteristic function (baseline separate)."""
    values=np.asarray(values);result=np.zeros(n)
    if values.shape!=(1<<n,):raise ValueError('One value is required per coalition')
    for i,(ids,weights) in enumerate(_shapley_terms(n)):
        result[i]=weights@(values[ids|(1<<i)]-values[ids])
    return result


class MathModel:
    def __init__(self,data: EngineData, personal: PersonalBayes | None = None, weights: ModelWeights | None = None):
        self.data=data; self.personal=personal; self.weights=weights or ModelWeights()
        if self.weights.role_pairs.shape!=(5,5) or not np.allclose(self.weights.role_pairs,self.weights.role_pairs.T):
            raise ValueError('Role-pair weights must be symmetric 5x5')
        if personal is not None and 'role_pair_diagonal' in personal.summary and not np.allclose(
                personal.summary['role_pair_diagonal'],np.diag(self.weights.role_pairs)):
            raise ValueError('Rebuild personal Bayes with the model role-pair weights')
        self.upper=np.triu(self.weights.role_pairs,1)
        self.scoring_coefficients=np.ones(len(COMPONENT_NAMES))
        self.blue_intercept=float(data.side_bias)
        self.ml_runtime=None

    def _penalties(self, own, enemy, *, components=False):
        f=self.data.composition[own]; other=self.data.composition[enemy]
        count=(own>0).sum(axis=1); opp_count=(enemy>0).sum(axis=1)
        summed=f.sum(axis=1); opposing=other.sum(axis=1)
        mean=summed/np.maximum(count[:,None],1); opp_mean=opposing/np.maximum(opp_count[:,None],1)
        # Empty slots are not evidence of a full AD/AP team, including Shapley coalitions.
        damage=self.weights.damage_skew*((np.maximum(summed[:,0]/5.-.72,0)**2)+(np.maximum(summed[:,1]/5.-.72,0)**2))*opposing[:,6]
        cc=self.weights.cc_deficit*np.maximum(self.weights.cc_target*count/5-summed[:,3],0)**2
        poke=mean[:,8]*mean[:,7]
        arch=self.weights.archetype*poke*np.maximum(opp_mean[:,4]-mean[:,5],0)
        trap=self.weights.spike_trap*np.maximum(self.data.early_late[own].sum(axis=1)/np.maximum(count,1),0)*opp_mean[:,7]*opp_mean[:,5]
        return dict(damage=damage,cc=cc,archetype=arch,spike=trap) if components else damage+cc+arch+trap

    def score_batch(self, own, enemy, *, side=0, local_role: int | None = None, components=False):
        own=np.asarray(own,dtype=int).reshape(-1,5);enemy=np.asarray(enemy,dtype=int).reshape(-1,5)
        own,enemy=np.broadcast_arrays(own,enemy)
        base=self.data.base[own].sum(axis=1)-self.data.base[enemy].sum(axis=1)
        ally=((self.data.ally[own[:,:,None],own[:,None,:]]-self.data.ally[enemy[:,:,None],enemy[:,None,:]])*self.upper).sum(axis=(1,2))
        opposition=(self.data.opponent[own[:,:,None],enemy[:,None,:]]*self.weights.role_pairs).sum(axis=(1,2))
        our_penalty=self._penalties(own,enemy,components=True)
        their_penalty=self._penalties(enemy,own,components=True)
        penalties={k:their_penalty[k]-our_penalty[k] for k in our_penalty}
        composition=sum(penalties.values())
        personal=np.zeros(len(own))
        if self.personal is not None and local_role is not None:
            a=own[:,local_role];b=enemy[:,local_role]
            personal=self.personal.champion_offset[a]+self.personal.matchup_residual[a,b]
        bias=np.full(len(own),side*self.blue_intercept)
        parts=dict(base=base,ally=ally,opposition=opposition,**penalties)
        z=sum(parts[k]*self.scoring_coefficients[i] for i,k in enumerate(COMPONENT_NAMES))+personal+bias
        return {**parts,'composition':composition,'personal':personal,'side':bias,'z':z} if components else z

    def attribution(self,own,enemy,*,side=0,local_role=None):
        lineup=np.r_[own,enemy]
        masks=coalitions(10)
        nodes=np.where(masks,lineup,0)
        values=self.score_batch(nodes[:,:5],nodes[:,5:],side=side,local_role=local_role)
        phi=shapley_values(values,10)
        return dict(values=phi,baseline=float(values[0]),total=float(values[-1]),coalitions=1024)

    def team_attribution(self,own,enemy,*,side=0,local_role=None):
        """32 coalitions: our five players with the entire enemy team held fixed."""
        own=np.asarray(own);values=self.score_batch(np.where(coalitions(5),own,0),enemy,side=side,local_role=local_role)
        return dict(values=shapley_values(values,5),baseline=float(values[0]),total=float(values[-1]),coalitions=32)

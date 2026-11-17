"""Read-only draft recommendations. All scoring runs in RAM with NumPy."""
from __future__ import annotations

import numpy as np

from src.common.config import EngineSettings
from src.common.metadata import PlayerPool
from src.common.types import DraftState, PlayerSlot, Role, TeamSide
from src.engine.flex_solver import solve_flex
from src.engine.math_model import MathModel, sigmoid, COMPONENT_NAMES
from src.engine.activity import ActivityGate
from src.engine.personal_lane import PersonalLaneProfile

ROLES=tuple(Role)


def lower_tail_cvar(values, probabilities, alpha=.15):
    """Exact weighted lower tail with fractional mass at the quantile boundary."""
    if not 0<alpha<=1:raise ValueError('CVaR alpha must be in (0,1]')
    values=np.atleast_2d(np.asarray(values,float));probabilities=np.broadcast_to(probabilities,values.shape).astype(float)
    if not np.isfinite(values).all() or not np.isfinite(probabilities).all() or (probabilities<0).any() or (probabilities.sum(axis=1)<=0).any():
        raise ValueError('Invalid CVaR distribution')
    probabilities=probabilities/probabilities.sum(axis=1,keepdims=True)
    order=np.argsort(values,axis=1);v=np.take_along_axis(values,order,axis=1);p=np.take_along_axis(probabilities,order,axis=1)
    before=np.cumsum(p,axis=1)-p
    mass=np.minimum(p,np.maximum(alpha-before,0))
    return (v*mass).sum(axis=1)/alpha


class Simulator:
    def __init__(self, model: MathModel, pool: PlayerPool, settings: EngineSettings | None = None):
        self.model=model;self.data=model.data;self.pool=pool;self.settings=settings or EngineSettings()
        self.personal_lane = getattr(model, 'personal_lane', PersonalLaneProfile())
        self.activity=ActivityGate(getattr(model,'history_rows',()),as_of_ms=getattr(model,'as_of_ms',0),settings=self.settings,primary_role=pool.primary_role)
        self.pool_by_role={r:[p for p in pool.pool if p.role==r and self.activity.entry(p)['active']] if r in pool.allowed_roles else [] for r in ROLES}

    def _fallback(self,role):
        return self.pool.off_role_mode=='safe_meta' and ROLES[role]!=self.pool.primary_role and ROLES[role] in self.pool.allowed_roles

    def _safe_meta(self,role):
        nodes=1+5*np.arange(len(self.data.champion_ids))+role
        known_otp=(self.data.otp_n[nodes]>=self.settings.fallback_otp_min_group).all(axis=1)
        mask=(np.isfinite(self.data.difficulty[nodes]) & (self.data.difficulty[nodes]<=self.settings.fallback_max_difficulty)
              & (self.data.counts[nodes]>=self.settings.fallback_min_games)
              & (self.data.master_counts[nodes]>=self.settings.fallback_min_master_games)
              & (~known_otp | (self.data.otp[nodes]<=self.settings.fallback_max_otp_skew)))
        return self.data.champion_ids[mask].tolist()

    def _prepare(self,state,locked_enemy_roles=None,local_role_override=None):
        teams=[];roles=[];results=[]
        for side,source in enumerate((state.my_team,state.their_team)):
            slots=list(source)
            if len(slots)>5:raise ValueError('Too many team slots')
            slots += [PlayerSlot(cell_id=100+side*5+i) for i in range(5-len(slots))]
            champions=[p.champion_id if p.is_locked else 0 for p in slots]
            priors=np.array([self.data.role_priors[self.data.champion_index[c]] if c in self.data.champion_index else np.full(5,.2) for c in champions])
            constraints={p.cell_id:p.assigned_position for p in slots if p.assigned_position} if side==0 else dict(locked_enemy_roles or {})
            if side==0 and local_role_override is not None: constraints[state.local_player_cell_id]=Role(local_role_override)
            result=solve_flex(champions,priors,cell_ids=[p.cell_id for p in slots],locked_enemy_roles=constraints)
            nodes=np.zeros(5,dtype=int);by_role=[None]*5
            for p,c,r in zip(slots,champions,result.map_roles):nodes[r]=self.data.node(c,r);by_role[r]=p
            teams.append(nodes);roles.append(by_role);results.append(result)
        local=Role(local_role_override) if local_role_override else state.local_role
        local_index=ROLES.index(local) if local is not None else None
        side=1 if state.my_side==TeamSide.BLUE else -1 if state.my_side==TeamSide.RED else 0
        return teams,roles,results,local_index,side

    def _available(self,state,role,*,local=False,current=0):
        blocked=set(state.my_bans+state.their_bans)
        blocked.update(p.champion_id for p in state.my_team+state.their_team if p.is_locked and p.champion_id!=current)
        if local:
            candidates=self._safe_meta(role) if self._fallback(role) else [p.champion_id for p in self.pool_by_role[ROLES[role]]]
        else:
            candidates=[int(c) for i,c in enumerate(self.data.champion_ids) if self.data.counts[1+5*i+role]>=self.settings.global_min_role_games]
        return [c for c in candidates if c not in blocked]

    def _rank(self,state,own,enemy,role,team,candidates,side,local_role,*,local=False,wildcard=False,top_k=None):
        if not candidates:return []
        count=len(candidates);mine=np.tile(own,(count,1));theirs=np.tile(enemy,(count,1))
        nodes=np.array([self.data.node(c,role) for c in candidates])
        (mine if team==0 else theirs)[:,role]=nodes
        z=self.model.score_batch(mine,theirs,side=side,local_role=local_role)
        p=sigmoid(z) if team==0 else sigmoid(-z)
        risk=np.zeros(count)
        fallback=local and self._fallback(role)
        if local and not fallback and enemy[role]==0:
            answers=self._available(state,role)
            # A candidate cannot face its own champion; renormalize each candidate's response distribution.
            if answers:
                enemy_nodes=np.array([self.data.node(c,role) for c in answers])
                d=self.data.demand(role)[[self.data.champion_index[c] for c in answers]]
                delta=self.data.opponent[np.ix_(nodes,enemy_nodes)]
                response=d[None,:]*np.exp(np.clip(-self.settings.response_temperature*delta,-30,30))
                response*=np.array(candidates)[:,None]!=np.array(answers)[None,:]
                valid=response.sum(axis=1)>0
                a=np.repeat(mine,len(answers),axis=0);b=np.repeat(theirs,len(answers),axis=0)
                b[:,role]=np.tile(enemy_nodes,count)
                outcomes=sigmoid(self.model.score_batch(a,b,side=side,local_role=local_role)).reshape(count,-1)
                if valid.any():
                    response[valid]/=response[valid].sum(axis=1,keepdims=True)
                    # Ranking probability is the expectation under the same response distribution.
                    p[valid]=(outcomes[valid]*response[valid]).sum(axis=1)
                    if not wildcard:
                        risk[valid]=1-lower_tail_cvar(outcomes[valid],response[valid],self.settings.cvar_alpha)
        utility=p.copy()
        gd=self.data.gd15[nodes]
        comforts={entry.champion_id:self.activity.entry(entry)['effective_comfort'] for entry in self.pool_by_role[ROLES[role]]}
        if local:
            utility-=self.settings.lambda_risk*risk
            if fallback or wildcard:
                utility-=self.settings.fallback_difficulty_weight*self.data.difficulty[nodes]/10
            else:
                utility-=self.settings.comfort_utility_weight*np.array([1-comforts.get(c,0) for c in candidates])
            utility-=self.settings.otp_utility_weight*self.data.otp[nodes]
            utility+=self.settings.early_preference_weight*np.clip(np.nan_to_num(gd)/self.settings.early_gold_scale,-1,1)
        else:
            # Ranking caution, not a calibrated interval for the whole draft probability.
            utility-=self.settings.global_confidence_weight*self.model.scoring_coefficients[0]*self.data.base_std[nodes]
        role_total=max(self.data.popularity_counts[1+role::5].sum(),1)
        return [dict(champion_id=int(c),p_win=float(p[i]) if side else None,expected_gd15=float(gd[i]) if np.isfinite(gd[i]) else None,
                     **(self.personal_lane.get(c, ROLES[role].value) if local else {}),
                     recommendation_utility=float(utility[i]),cvar_loss=float(risk[i]),training_n=int(self.data.counts[nodes[i]]),
                     role_pick_rate=float(self.data.popularity_counts[nodes[i]]/role_total),
                     popularity_n=int(self.data.popularity_counts[nodes[i]]),
                     confidence_penalty=float(self.settings.global_confidence_weight*self.model.scoring_coefficients[0]*self.data.base_std[nodes[i]]) if not local else 0.,
                     gd15_n=int(self.data.gd15_n[nodes[i]]),
                     gd15_std=float(self.data.gd15_std[nodes[i]]) if np.isfinite(self.data.gd15_std[nodes[i]]) else None,
                     comfort=comforts.get(c) if local else None,
                     activity=self.activity.status(c,ROLES[role]) if local else None,
                     difficulty=float(self.data.difficulty[nodes[i]]) if fallback or wildcard else None,
                     master_n=int(self.data.master_counts[nodes[i]]) if fallback or wildcard else None,
                     otp_evidence='observed' if (self.data.otp_n[nodes[i]]>=self.settings.fallback_otp_min_group).all() else 'insufficient')
                for i,c in sorted(enumerate(candidates),key=lambda x:(-utility[x[0]],x[1]))[:top_k]]

    def _wildcards(self,state,own,enemy,local_role,side,local_recommendation):
        result=dict(top_picks=[],reason=None,pool_options=0,best_pool_p_win=None,
                    min_p_win_gain=self.settings.wildcard_min_p_win_gain,
                    min_pool_options=self.settings.wildcard_min_pool_options)
        if (not self.settings.wildcard_enabled or self.pool.primary_role!=Role.BOTTOM
                or local_role!=3 or local_recommendation is None or local_recommendation['locked']
                or Role.BOTTOM not in self.pool.allowed_roles):
            result['reason']='not_applicable'
            return result
        main=local_recommendation['top_picks']
        result['pool_options']=len(main)
        known=[p['p_win'] for p in main if p['p_win'] is not None]
        best=max(known) if known else None
        result['best_pool_p_win']=best
        depleted=len(main)<self.settings.wildcard_min_pool_options
        personal={p.champion_id for p in self.pool.pool}
        available=set(self._available(state,3))
        candidates=[c for c in self._safe_meta(3) if c not in personal and c in available]
        # Same response expectation as main picks; no CVaR computation outside the personal pool.
        ranked=self._rank(state,own,enemy,3,0,candidates,side,local_role,local=True,wildcard=True)
        eligible=[]
        for pick in ranked:
            gain=pick['p_win']-best if pick['p_win'] is not None and best is not None else None
            if depleted or (gain is not None and gain>=self.settings.wildcard_min_p_win_gain):
                eligible.append(dict(pick,p_win_gain=gain,
                                     trigger='pool_depleted' if depleted else 'probability_gain'))
        eligible.sort(key=lambda p:(-(p['p_win'] if p['p_win'] is not None else p['recommendation_utility']),p['champion_id']))
        limit=self.settings.wildcard_depleted_options if depleted else self.settings.wildcard_max_options
        result['top_picks']=eligible[:limit]
        result['reason']=('pool_depleted' if depleted else 'probability_gain') if eligible else 'no_eligible_wildcard'
        return result

    def bans(self,state,local_role,*,prepared_teams=None,side=None):
        protected=set(state.my_bans+state.their_bans)
        protected.update(p.champion_id for p in state.my_team+state.their_team if p.champion_id)
        protected.update(p.hover_champion_id for p in state.my_team if p.hover_champion_id)
        protected.update(p.champion_id for p in self.pool.pool if p.enabled)
        threat=np.zeros(len(self.data.champion_ids))
        opportunity=np.zeros_like(threat)
        synergy_opportunity=np.zeros_like(threat)
        if prepared_teams is None:
            prepared_teams,_,_,_,side=self._prepare(state)
        teams=prepared_teams
        own,enemy=teams
        own_scenarios=[own.copy()];scenario_weights=np.ones(1)
        if local_role is not None and not own[local_role]:
            available=set(self._available(state,local_role,local=True))
            choices=[p for p in self.pool_by_role[ROLES[local_role]] if p.champion_id in available]
            if choices:
                own_scenarios=[]
                for entry in choices:
                    row=own.copy();row[local_role]=self.data.node(entry.champion_id,local_role);own_scenarios.append(row)
                scenario_weights=np.array([self.activity.entry(p)['effective_comfort'] for p in choices])
                if not scenario_weights.sum():scenario_weights=np.ones(len(choices))
                scenario_weights/=scenario_weights.sum()
        own_scenarios=np.array(own_scenarios)
        current=sigmoid(self.model.score_batch(own_scenarios,enemy,side=side,local_role=local_role))
        for role in range(5):
            nodes=1+5*np.arange(len(threat))+role
            if not enemy[role]:
                mine=np.repeat(own_scenarios,len(nodes),axis=0)
                theirs=np.tile(enemy,(len(mine),1));theirs[:,role]=np.tile(nodes,len(own_scenarios))
                after=sigmoid(self.model.score_batch(mine,theirs,side=side,local_role=local_role)).reshape(len(own_scenarios),-1)
                pressure=scenario_weights@np.maximum(current[:,None]-after,0)
                threat+=self.data.demand(role)*pressure
            if not own_scenarios[:,role].any():
                mine=np.repeat(own_scenarios,len(nodes),axis=0);mine[:,role]=np.tile(nodes,len(own_scenarios))
                benefit_z=self.model.score_batch(mine,enemy,side=side,local_role=local_role).reshape(len(own_scenarios),-1)
                benefit=sigmoid(benefit_z)
                # Retain positive ADC-pool synergy as a BAN PREFERENCE even when
                # global calibration rejects synergy as a win-probability feature.
                # Add only the unrepresented portion, so it is not charged twice.
                if local_role is not None and role!=local_role:
                    pool_nodes=own_scenarios[:,local_role]
                    raw=np.maximum(self.data.ally[np.ix_(pool_nodes,nodes)],0)*self.model.weights.role_pairs[local_role,role]
                    missing=max(self.settings.ban_pool_synergy_weight-self.model.scoring_coefficients[1],0)
                    protected_benefit=sigmoid(benefit_z+missing*raw)
                    synergy_opportunity+=self.data.demand(role)*(scenario_weights@(protected_benefit-benefit))
                    benefit=protected_benefit
                opportunity+=self.data.demand(role)*(scenario_weights@np.maximum(benefit-current[:,None],0))
        access=self.settings.ban_blue_access if side==1 else self.settings.ban_red_access
        net=threat-self.settings.ban_opportunity_weight*access*opportunity
        choices=[i for i,c in enumerate(self.data.champion_ids) if int(c) not in protected and net[i]>0
                 and self.data.counts[1+5*i:1+5*(i+1)].sum()>0]
        maximum=max((net[i] for i in choices),default=1.)
        return [dict(champion_id=int(self.data.champion_ids[i]),score_0_to_10=float(10*net[i]/maximum),
                     expected_threat=float(threat[i]),ally_opportunity=float(opportunity[i]),
                     pool_synergy_opportunity=float(synergy_opportunity[i]),
                     opportunity_access=access,net_ban_value=float(net[i]))
                for i in sorted(choices,key=lambda i:(-net[i],int(self.data.champion_ids[i])))[:10]]

    def _ml_check(self,result,own,enemy,local_role,side,state):
        runtime=self.model.ml_runtime
        result['math_p_win']=result['p_win'];result['math_logit']=result['logit'];result['ml_delta_logit']=0.
        result['ml']=dict(enabled=runtime is not None,status='disabled',batch_size=0,inference_ms=0.)
        local_groups=[r for r in result['recommendations'] if r['team']==0 and r['cell_id']==state.local_player_cell_id]
        others=[r for r in result['recommendations'] if r not in local_groups]
        wildcard_group=dict(team=0,role='BOTTOM',top_picks=result['wildcard']['top_picks'])
        groups=local_groups+[wildcard_group]+others
        candidates=[(row,pick) for row in local_groups+[wildcard_group] for pick in row['top_picks']]
        for depth in range(5):
            for row in others:
                if depth<len(row['top_picks']):candidates.append((row,row['top_picks'][depth]))
        for row,pick in candidates:
            pick['ml_p_win']=None;pick['ml_status']='disabled' if runtime is None else 'outside_batch'
        if runtime is None:return
        result['ml']['status']='partial_draft_not_validated'
        if not side:return
        scenarios=[];targets=[]
        if own.all() and enemy.all():scenarios.append((own.copy(),enemy.copy()));targets.append(None)
        batch_limit=runtime.max_candidates+len(scenarios)
        for row,pick in candidates:
            if len(scenarios)>=batch_limit:break
            a,b=own.copy(),enemy.copy();role=ROLES.index(Role(row['role']))
            (a if row['team']==0 else b)[role]=self.data.node(pick['champion_id'],role)
            if not a.all() or not b.all():
                pick['ml_status']='partial_draft_not_validated';continue
            scenarios.append((a,b));targets.append((row,pick))
        if not scenarios:return
        mine=np.array([x[0] for x in scenarios]);theirs=np.array([x[1] for x in scenarios])
        global_z=self.model.score_batch(mine,theirs,side=side)
        total_z=self.model.score_batch(mine,theirs,side=side,local_role=local_role)
        predicted,elapsed=runtime.predict(self.model,mine,theirs,global_z,side)
        final_z=predicted+(total_z-global_z)  # Personal layer stays separate from global ML calibration.
        for i,target in enumerate(targets):
            if target is None:
                result['p_win']=float(sigmoid(final_z[i]));result['logit']=float(final_z[i])
                result['ml_delta_logit']=float(final_z[i]-total_z[i])
            else:
                row,pick=target;p=float(sigmoid(final_z[i] if row['team']==0 else -final_z[i]))
                pick['math_p_win']=pick['p_win'];pick['ml_p_win']=p;pick['ml_status']='checked'
                pick['recommendation_utility']+=p-pick['p_win'];pick['p_win']=p
        for row in groups:row['top_picks'].sort(key=lambda p:(-p['recommendation_utility'],p['champion_id']))
        if local_groups and result['wildcard']['top_picks']:
            main=local_groups[0]['top_picks'];best=max((p['p_win'] for p in main),default=None)
            wildcard=result['wildcard'];kept=[]
            for pick in wildcard['top_picks']:
                gain=pick['p_win']-best if best is not None else None
                if wildcard['pool_options']<wildcard['min_pool_options'] or (gain is not None and gain>=wildcard['min_p_win_gain']):
                    kept.append(dict(pick,p_win_gain=gain))
            wildcard['top_picks']=sorted(kept,key=lambda p:-p['p_win'])
            wildcard['best_pool_p_win']=best
        result['ml'].update(status='checked_complete_scenarios',batch_size=len(scenarios),inference_ms=elapsed)

    def _explain_local_picks(self,result,own,enemy,local_role,side,state):
        """Conditional mathematical contribution vs an empty own slot, not probability pp.

        Use only current champions/MAP roles, not hypothetical best-response enemies.
        The existing CVaR/comfort utility and any residual ML are deliberately separate.
        """
        if local_role is None:return
        local=next((r for r in result['recommendations'] if r['team']==0 and r['cell_id']==state.local_player_cell_id),None)
        picks=(local['top_picks'] if local else [])+result['wildcard']['top_picks']
        if not picks:return
        nodes=np.array([self.data.node(p['champion_id'],local_role) for p in picks])
        empty=own.copy();empty[local_role]=0
        mine=np.tile(empty,(len(picks),1));mine[:,local_role]=nodes
        before=self.model.score_batch(empty,enemy,side=side,local_role=local_role,components=True)
        after=self.model.score_batch(mine,enemy,side=side,local_role=local_role,components=True)
        delta={name:(after[name]-before[name])*self.model.scoring_coefficients[i] for i,name in enumerate(COMPONENT_NAMES)}
        lane=delta['opposition']*0
        if enemy[local_role]:
            lane=self.data.opponent[nodes,enemy[local_role]]*self.model.weights.role_pairs[local_role,local_role]*self.model.scoring_coefficients[2]
        grouped=dict(meta=delta['base'],lane=lane,synergy=delta['ally'],
                     enemy_team=delta['opposition']-lane,
                     composition=sum(delta[k] for k in ('damage','cc','archetype','spike')),
                     personal=after['personal']-before['personal'])
        labels=dict(meta='meta',lane='linia',synergy='synergia',enemy_team='wrogowie',composition='skład',personal='historia')
        for i,pick in enumerate(picks):
            effects={name:float(values[i]) for name,values in grouped.items()}
            strongest=sorted((name for name,value in effects.items() if abs(value)>=.005),key=lambda name:-abs(effects[name]))[:2]
            parts=[labels[name]+(' +' if effects[name]>0 else ' −') for name in strongest]
            if not parts:parts=['brak wyraźnej przewagi']
            if not enemy[local_role]:parts.append('linia ?')
            pick['reason']=' · '.join(parts)
            pick['explanation']=dict(scope='current_champions_MAP_roles_vs_empty_own_slot',
                effects_logit=effects,total_logit_delta=float(after['z'][i]-before['z'][0]),
                opponent_inferred=bool(enemy[local_role]),ml_and_preference_utility_excluded=True)

    def analyze(self,state: DraftState,*,locked_enemy_roles=None,local_role_override=None,include_attribution=True):
        if not state.is_in_champ_select:return dict(active=False)
        teams,slots,flex,local_role,side=self._prepare(state,locked_enemy_roles,local_role_override)
        own,enemy=teams
        z=float(self.model.score_batch(own,enemy,side=side,local_role=local_role)[0]);prob=float(sigmoid(z))
        recommendations=[]
        for team in range(2):
            for role in range(5):
                slot=slots[team][role];local=team==0 and slot.is_local_player
                candidates=[] if local and local_role is None else self._available(state,role,local=local,current=slot.champion_id)
                fallback=local and self._fallback(role)
                limit=5 if fallback else 3
                ranked=self._rank(state,own,enemy,role,team,candidates,side,local_role,local=local,top_k=limit)
                recommendations.append(dict(team=team,cell_id=slot.cell_id,role=ROLES[role].value,locked=slot.is_locked,
                    actionable=not slot.is_locked,mode='Auto-Fill Safe' if fallback else 'personal_pool' if local else 'global_meta',
                    reason='insufficient_safe_meta_support' if fallback and len(ranked)<5 else 'role_or_pool_missing' if local and not ranked else None,
                    top_picks=ranked[:limit]))
        local_node=own[local_role] if local_role is not None else 0
        local_recommendation=next((r for r in recommendations if r['team']==0 and r['cell_id']==state.local_player_cell_id),None)
        gd=self.data.gd15[local_node]
        full=bool(own.all() and enemy.all())
        personal_effect=float(self.model.score_batch(own,enemy,side=side,local_role=local_role,components=True)['personal'][0])
        # A sharp inferred posterior is not observed role truth. Validation used
        # known role assignments, so only explicit enemy overrides certify this scope.
        roles_certain=bool(locked_enemy_roles and all(p.cell_id in locked_enemy_roles for p in state.their_team)
                           and all(p.assigned_position is not None for p in state.my_team))
        calibrated=bool(self.data.metadata.get('calibrated',False) and full and roles_certain and abs(personal_effect)<1e-12)
        warnings=[]
        if not calibrated:warnings.append('uncalibrated_phase3_model' if not self.data.metadata.get('calibrated') else 'calibration_outside_validated_scope')
        if not side:warnings.append('unknown_team_side')
        if any(np.count_nonzero(f.probabilities>1e-8)>1 for f in flex):warnings.append('scoring_uses_joint_MAP_roles; marginals_reported_separately')
        if not self.data.metadata.get('ban_observed_matches'):warnings.append('ban_rate_unavailable; demand_uses_pick_rate')
        if (self.data.counts[own[own>0]]<20).any() or (self.data.counts[enemy[enemy>0]]<20).any():warnings.append('sparse_global_support')
        result=dict(active=True,p_win=prob if side else None,expected_gd15=float(gd) if np.isfinite(gd) else None,
            **self.personal_lane.get(self.data.champion(local_node), ROLES[local_role].value if local_role is not None else ''),
            personal_gd15_window_days=self.personal_lane.window_days,
            gd15_n=int(self.data.gd15_n[local_node]),
            popularity_scope=self.data.metadata.get('region_policy',{}).get('priority_platforms',[]),
            recommendation_utility=prob,logit=z,calibrated=calibrated,recommendations=recommendations,
            bans=self.bans(state,local_role,prepared_teams=teams,side=side),enemy_role_probabilities=flex[1].marginals.tolist(),
            enemy_map_roles=[ROLES[i].value for i in flex[1].map_roles],warnings=warnings,
            below_dodge_threshold=bool(side and prob<self.settings.dodge_warning_wr_threshold),
            dodge_warning=bool(side and calibrated and self.settings.dodge_enabled and self.data.metadata.get('dodge_validated',False)
                               and prob<self.settings.dodge_warning_wr_threshold),
            dodge_threshold=self.settings.dodge_warning_wr_threshold,dodge_cost_note='Apex: -20 LP and MMR impact; no automated action')
        result['pool_activity']=[dict(champion_id=p.champion_id,role=p.role.value,**self.activity.entry(p)) for p in self.pool.pool]
        result['wildcard']=self._wildcards(state,own,enemy,local_role,side,local_recommendation)
        self._ml_check(result,own,enemy,local_role,side,state)
        self._explain_local_picks(result,own,enemy,local_role,side,state)
        result['below_dodge_threshold']=bool(side and result['p_win']<self.settings.dodge_warning_wr_threshold)
        result['dodge_warning']=bool(calibrated and self.settings.dodge_enabled and self.data.metadata.get('dodge_validated',False)
                                     and result['below_dodge_threshold'])
        if include_attribution:
            attribution=self.model.attribution(own,enemy,side=side,local_role=local_role)
            result['attribution']={**attribution,'values':attribution['values'].tolist()}
        return result


class DraftAnalyzer:
    """Capture decision context when observed. Never reconstruct decisions from final trades."""
    def __init__(self,simulator):self.simulator=simulator;self.previous=None;self.events=[]

    def update(self,state):
        if not state.is_in_champ_select:
            self.previous=None;self.events=[];return self.simulator.analyze(state)
        old=self.previous
        if old is not None and (state.game_id!=old.game_id or len(state.pick_history)<len(old.pick_history)):
            old=None;self.events=[]
        result=self.simulator.analyze(state)
        if old is not None and state.history_complete and old.history_complete:
            known={p.action_id for p in old.pick_history};new=[p for p in state.pick_history if p.action_id not in known]
            if new:
                before=self.simulator.analyze(old,include_attribution=False)
                shift=None if before['p_win'] is None or result['p_win'] is None else result['p_win']-before['p_win']
                for pick in new:
                    regret=None;reason=None
                    slot=next((p for p in old.my_team+old.their_team if p.cell_id==pick.actor_cell_id),None)
                    if len(new)!=1:reason='multiple_locks_between_polls; only joint shift known'
                    elif slot is None or slot.assigned_position is None or pick.is_ally_action is not True:
                        reason='actor_role_unobserved'
                    else:
                        teams,slots,flex,local_role,side=self.simulator._prepare(old)
                        role=ROLES.index(slot.assigned_position);local=slot.is_local_player
                        candidates=self.simulator._available(old,role,local=local)
                        if pick.champion_id not in candidates:reason='chosen_champion_outside_comparison_pool'
                        else:
                            ranked=self.simulator._rank(old,*teams,role,0,candidates,side,local_role,local=local)
                            if self.simulator.model.ml_runtime is not None:
                                shown=next((r for r in before['recommendations'] if r['team']==0 and r['cell_id']==slot.cell_id),None)
                                checked={p['champion_id']:p for p in shown['top_picks'] if p.get('ml_status')=='checked'} if shown else {}
                                if checked:
                                    if pick.champion_id not in checked:
                                        reason='chosen_champion_outside_ml_shortlist'
                                    else:
                                        ranked=sorted(checked.values(),key=lambda p:-p['recommendation_utility'])
                            chosen=next(r for r in ranked if r['champion_id']==pick.champion_id)
                            if reason is None:regret=chosen['recommendation_utility']-ranked[0]['recommendation_utility']
                    self.events.append(dict(action_id=pick.action_id,actor_cell_id=pick.actor_cell_id,champion_id=pick.champion_id,
                        order=pick.order,marginal_shift=shift if len(new)==1 else None,joint_marginal_shift=shift,
                        pick_regret=regret,reason=reason))
        self.previous=state.model_copy(deep=True)
        result['pick_events']=list(self.events)
        return result

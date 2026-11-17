"""Offline bootstrap only. Live engine modules never import Polars or perform IO."""
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from src.common.config import ARTIFACTS_DIR, RAW_DATA_DIR, CONFIG_DIR, AppConfig
from src.common.files import write_json
from src.common.metadata import load_champion_traits
from src.engine.math_model import EngineData, MathModel, ModelWeights, PersonalBayes
from src.engine.personal_lane import PersonalLaneProfile, lane_observations


def load_engine(artifact_dir: Path, config: AppConfig, *, raw_root: Path = RAW_DATA_DIR, as_of_ms: int | None = None,
                include_personal=True, enable_phase5=True):
    import polars as pl
    metadata=json.loads((artifact_dir/'metadata.json').read_text(encoding='utf-8'))
    if metadata.get('schema_version') not in (3,4):
        raise ValueError('Engine artifacts need rebuilding: run build-matrices --patch '+metadata['patch'])
    as_of_ms=as_of_ms or int(datetime.now(timezone.utc).timestamp()*1000)
    if metadata['training_cutoff_ms']>as_of_ms: raise ValueError('Artifact contains information after requested as-of time')
    path=artifact_dir/'engine_cache.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=metadata['artifact_sha256']: raise ValueError('Artifact hash mismatch')
    with np.load(path,allow_pickle=False) as archive: cache={k:archive[k].copy() for k in archive.files}
    if list(cache['roles'])!=['TOP','JUNGLE','MIDDLE','BOTTOM','UTILITY']: raise ValueError('Unexpected role order')
    cmap=json.loads((ARTIFACTS_DIR/'champion_map.json').read_text(encoding='utf-8'))
    champion_ids=np.array(sorted(set(map(int,cmap['id_to_name']))|set(map(int,cache['champion_ids']))))
    n=1+len(champion_ids)*5
    index={int(c):i for i,c in enumerate(champion_ids)}
    target=np.array([1+5*index[int(c)]+r for c in cache['champion_ids'] for r in range(5)])
    base=np.zeros(n); counts=np.zeros(n); gd=np.full(n,np.nan);gd[0]=np.nan
    base[target]=cache['base_logit'].ravel();counts[target]=cache['games'].ravel();gd[target]=cache['gd15_expected'].ravel()
    opponent=np.zeros((n,n));ally=np.zeros((n,n))
    opponent[np.ix_(target,target)]=cache['opponent_delta'];ally[np.ix_(target,target)]=cache['ally_delta']
    popularity=counts.copy()
    popularity[target]=cache.get('popularity_games',cache['games']).ravel()
    priors=(popularity[1:].reshape(-1,5)+1)/(popularity[1:].reshape(-1,5).sum(axis=1,keepdims=True)+5)
    comp=np.zeros((n,9)); traits=load_champion_traits()
    empirical=cache['composition'].reshape(-1,5)
    # Explicit neutral fallbacks, with coverage carried in counts/metadata.
    defaults=np.array([.5,.5,0.,1000.,.5])
    for i,cid in enumerate(champion_ids):
        trait=traits.for_champion(cmap['id_to_key'].get(str(cid),''))
        nodes=slice(1+5*i,1+5*(i+1))
        comp[nodes,:3]=defaults[:3];comp[nodes,3]=defaults[4];comp[nodes,6]=defaults[3]/2000
        comp[nodes,4]=trait.engage;comp[nodes,5]=trait.disengage;comp[nodes,7]=trait.waveclear
        comp[nodes,8]=.5 if trait.range_type is None else float(trait.range_type=='RANGED')
    comp[target,:3]=np.where(np.isfinite(empirical[:,:3]),empirical[:,:3],defaults[:3])
    comp[target,3]=np.clip(np.nan_to_num(empirical[:,4],nan=.5),0,3)
    comp[target,6]=np.clip(np.nan_to_num(empirical[:,3],nan=1000)/2000,0,3)
    spike=np.zeros(n);otp=np.zeros(n)
    curve=cache['duration_wr'].reshape(-1,3);curve_n=cache['duration_n'].reshape(-1,3)
    spike[target]=np.nan_to_num(curve[:,0]-curve[:,2])*np.minimum(curve_n[:,0],curve_n[:,2])/(np.minimum(curve_n[:,0],curve_n[:,2])+50)
    otp[target]=np.maximum(np.nan_to_num(cache['otp_skew'].ravel()),0)
    ban_counts=np.zeros(len(champion_ids));ban_observed=0
    # Derive BR only from the same oldest training block, using already cached official payloads.
    splits=pl.read_parquet(artifact_dir/'splits.parquet')
    training=splits.filter((pl.col('split')=='matrix_train') & ~pl.col('purged_overlap'))['match_id']
    manifest=raw_root/'meta'/f"patch={metadata['patch']}"/'collection_metadata.json'
    priority=metadata.get('region_policy',{}).get('priority_platforms')
    if priority:
        training=[mid for mid in training if mid.split('_')[0].lower() in priority]
    has_manifest=manifest.is_file()
    scope=json.loads(manifest.read_text(encoding='utf-8')).get('api_scope') if has_manifest else None
    support_path=artifact_dir/'runtime_support.json'
    cached_support=json.loads(support_path.read_text(encoding='utf-8')) if support_path.exists() else {}
    # A portable artifact can carry observed bans without its raw collection manifest.
    # With a local manifest, its scope still decides whether cached counts apply.
    support_scope_matches = cached_support.get('api_scope') == scope
    if not has_manifest and cached_support.get('ban_observed', 0) > 0:
        support_scope_matches = True
    support_valid=(cached_support.get('artifact_sha256')==metadata['artifact_sha256'] and support_scope_matches
                   and cached_support.get('champion_ids')==champion_ids.tolist())
    if support_valid:
        ban_counts=np.array(cached_support['ban_counts'],dtype=float);ban_observed=cached_support['ban_observed']
    for mid in (() if support_valid else training):
        matches=[raw_root/'cache'/scope/'match'/f'{mid}.json.gz'] if scope else list((raw_root/'cache').glob(f'*/match/{mid}.json.gz'))
        matches=[p for p in matches if p.exists()]
        if not matches: continue
        with gzip.open(matches[0],'rt') as f: raw=json.load(f)
        teams=raw.get('info',{}).get('teams',[])
        if len(teams)!=2 or any(not isinstance(t.get('bans'),list) for t in teams): continue
        banned={b.get('championId',0) for t in teams for b in t['bans']}
        ban_observed+=1
        for cid in banned:
            if cid in index:ban_counts[index[cid]]+=1
    if not support_valid:
        write_json(support_path,dict(artifact_sha256=metadata['artifact_sha256'],api_scope=scope,
            champion_ids=champion_ids.tolist(),ban_counts=ban_counts.tolist(),ban_observed=ban_observed))
    metadata=dict(metadata,ban_observed_matches=ban_observed,calibrated=False,
                  composition_fallback='neutral/heuristic when no observed feature; inspect training counts')
    data=EngineData(champion_ids,base,counts,priors,comp,opponent,ally,gd,spike,otp,
                    ban_counts/max(ban_observed,1),metadata['side_bias_logit'],metadata)
    data.popularity_counts=popularity
    data.gd15_n[target]=cache['gd15_n'].ravel()
    data.gd15_std[target]=cache['gd15_std'].ravel()
    data.base_std[target]=cache['base_std'].ravel()
    data.master_counts[target]=cache['tier_counts'].reshape(-1,3)[:,0]
    safety_file=CONFIG_DIR/'offrole_safety.json'
    if safety_file.exists():
        safety=json.loads(safety_file.read_text())
        role_names=['TOP','JUNGLE','MIDDLE','BOTTOM','UTILITY']
        for role,entries in safety['roles'].items():
            for entry in entries:
                value=float(entry['mechanical_complexity'])
                if not 0<=value<=10:raise ValueError('Invalid reviewed mechanical complexity')
                node=data.node(entry['champion_id'],role_names.index(role))
                if node:data.difficulty[node]=value
        data.metadata['difficulty_source']='config/offrole_safety.json: conservative manual role filter'
    data.otp_n[target]=cache['otp_n'].reshape(-1,2)
    history=raw_root/'private/my_games.parquet'
    rows=pl.read_parquet(history).to_dicts() if include_personal and history.exists() else []
    settings=config.engine
    weights=ModelWeights(spike_trap=settings.spike_trap_weight)
    personal=PersonalBayes.from_rows(rows,data,as_of_ms=as_of_ms,half_life_days=settings.personal_history_half_life_days,
        max_history_days=config.collector.max_history_days,tau_champion=settings.personal_tau_champion,
        tau_matchup=settings.personal_tau_matchup,resets=settings.personal_reset_before_ms,
        patch_weights=settings.personal_patch_weights,role_pairs=weights.role_pairs)
    model=MathModel(data,personal,weights)
    model.history_rows=rows
    model.as_of_ms=as_of_ms
    timeline_path = raw_root / 'private/my_timeline_features.parquet'
    timelines = pl.read_parquet(timeline_path).to_dicts() if include_personal and timeline_path.exists() else []
    observations = lane_observations(rows, timelines, as_of_ms=as_of_ms,
        max_history_days=config.collector.max_history_days, tolerance_ms=config.collector.timeline_tolerance_ms)
    model.personal_lane = PersonalLaneProfile(observations, window_days=config.collector.max_history_days)
    if enable_phase5:
        from src.ml.runtime import attach_phase5
        attach_phase5(model,artifact_dir,config,as_of_ms)
    return model

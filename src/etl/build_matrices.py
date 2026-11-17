"""Frozen, patch-specific training aggregates and chronological evaluation contracts.

Only the oldest block builds aggregates. Later blocks use those frozen aggregates;
no random participant split, current-match outcomes or future experience is used.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import glob
import os
from pathlib import Path
import tempfile

import numpy as np
import polars as pl

from src.collector.storage import atomic_parquet
from src.common.files import write_json
from src.common.types import Role
from src.common.regions import with_regions, EU_PLATFORMS
from src.etl.features import patch_of
from src.engine.math_model import hierarchical_strength

ROLES = [r.value for r in Role]
COMPOSITION = ['damage_ad_share','damage_ap_share','damage_true_share','frontline_per_min','hard_cc_per_min']
SPLITS = ['matrix_train','weight_train','calibration','test']


def temporal_split(games: pl.LazyFrame, *, test_not_before_ms: int | None = None) -> tuple[pl.DataFrame, dict]:
    matches = games.group_by('match_id').agg(pl.col('game_start_ms').first(),pl.col('game_end_ms').max()).collect().sort(['game_start_ms','match_id'])
    times = matches['game_start_ms'].unique().sort().to_list()
    if len(times) < 10:
        raise ValueError('At least 10 distinct match start times are required for four temporal blocks')
    cutoffs = [times[int(len(times)*fraction)] for fraction in (0.6,0.8,0.9)]
    if test_not_before_ms is not None:
        cutoffs[2]=max(cutoffs[2],test_not_before_ms)
    start,end = pl.col('game_start_ms'),pl.col('game_end_ms')
    split = (pl.when(start<cutoffs[0]).then(pl.lit(SPLITS[0])).when(start<cutoffs[1]).then(pl.lit(SPLITS[1]))
             .when(start<cutoffs[2]).then(pl.lit(SPLITS[2])).otherwise(pl.lit(SPLITS[3])))
    result=matches.with_columns(split.alias('split')).with_columns(
        (((pl.col('split')==SPLITS[0]) & (end>=cutoffs[0])) |
         ((pl.col('split')==SPLITS[1]) & (end>=cutoffs[1])) |
         ((pl.col('split')==SPLITS[2]) & (end>=cutoffs[2]))).alias('purged_overlap'))
    counts=result.filter(~pl.col('purged_overlap')).group_by('split').len()
    if set(counts['split']) != set(SPLITS):
        raise ValueError('Temporal blocks empty after overlap purge; collect more history')
    return result, dict(cutoffs_ms=cutoffs,counts=dict(counts.iter_rows()),purged_matches=result['purged_overlap'].sum())


def prior_experience(rows: pl.LazyFrame) -> pl.LazyFrame:
    keys=['puuid','champion_id','role']
    events=(rows.group_by(keys+['game_end_ms']).len().sort(keys+['game_end_ms'])
            .with_columns(pl.col('len').cum_sum().over(keys).alias('prior_games'))
            .select(keys+['game_end_ms','prior_games']).rename({'game_end_ms':'experience_available_ms'}))
    return (rows.sort('game_start_ms').join_asof(events.sort('experience_available_ms'),
        left_on='game_start_ms',right_on='experience_available_ms',by=keys,strategy='backward',allow_exact_matches=False,
        check_sortedness=False).with_columns(pl.col('prior_games').fill_null(0)))


def build_matrices(games_path: str | Path, output: Path, *, patch: str, timelines_path: str | Path | None = None,
                   pair_shrinkage: float = 200, prior_strength: float = 50, otp_min_games: int = 10,
                   side_prior_matches: float = 20000, gd15_prior_observations: float = 20,
                   cohort_path: Path | None = None, base_prior_mass: float = 100, diamond_prior_cap: float = 50, test_not_before_ms: int | None = None,
                   matrix_platforms: list[str] | None = None) -> dict:
    patch = patch_of(patch)
    if (output/'phase5/report.json').exists():
        raise ValueError('Evaluated artifacts are immutable; use a new --output-dir and a fresh test period')
    if not glob.glob(str(games_path)):
        raise ValueError('No match Parquet files found; run collect-meta first or supply --games')
    if timelines_path and not glob.glob(str(timelines_path)):
        raise ValueError('No timeline Parquet files match the supplied path')
    if pair_shrinkage <= 0 or prior_strength <= 0 or otp_min_games <= 0:
        raise ValueError('Smoothing and experience thresholds must be positive')
    if not np.isfinite([side_prior_matches,gd15_prior_observations]).all() or min(side_prior_matches,gd15_prior_observations)<0:
        raise ValueError('Side and GD15 prior masses must be finite and nonnegative')
    if not np.isfinite([base_prior_mass,diamond_prior_cap]).all() or base_prior_mass<=0 or diamond_prior_cap<0:
        raise ValueError('Invalid base hierarchy prior masses')
    games=(with_regions(pl.scan_parquet(str(games_path),missing_columns='insert')).filter(pl.col('patch')==patch)
           .unique(subset=['match_id','participant_id']).sort(['game_start_ms','match_id','participant_id']))
    # Refuse partial/duplicated teams rather than silently deriving misleading pair statistics.
    malformed=(games.group_by('match_id').agg(pl.len().alias('n'),pl.col('participant_id').n_unique().alias('ids'),
        pl.col('game_start_ms').n_unique().alias('starts'),pl.col('win').sum().alias('wins'))
        .filter((pl.col('n')!=10)|(pl.col('ids')!=10)|(pl.col('starts')!=1)|(pl.col('wins')!=5)).collect())
    if malformed.height: raise ValueError('Input contains incomplete or inconsistent matches')
    splits, split_meta=temporal_split(games,test_not_before_ms=test_not_before_ms)
    assigned=games.join(splits.lazy().select('match_id','split','purged_overlap'),on='match_id',how='inner')
    train=assigned.filter((pl.col('split')=='matrix_train') & ~pl.col('purged_overlap'))
    if matrix_platforms is not None:
        if not matrix_platforms:raise ValueError('Empty matrix region scope')
        train=train.filter(pl.col('platform').is_in(matrix_platforms))
    keys=['champion_id','role']
    valid=train.filter(pl.col('role').is_in(ROLES))
    stats=valid.group_by(keys).agg(pl.len().alias('n'),pl.col('win').sum().alias('wins'),
        *[pl.col(c).mean().alias(c) for c in COMPOSITION]).collect().sort(keys)
    if stats.is_empty(): raise ValueError('No valid champion/role observations in training block')
    total=train.select(pl.col('win').mean()).collect().item()
    observed_platforms=set(train.select('platform').unique().collect()['platform'])
    priority=[p for p in EU_PLATFORMS if p in observed_platforms]
    if not priority:priority=['na1'] if 'na1' in observed_platforms else sorted(observed_platforms)
    regional=train.filter(pl.col('platform').is_in(priority))
    # One Bernoulli observation per match, not five correlated blue participants.
    blue_results=(regional.filter(pl.col('team_id')==100).group_by('match_id')
                  .agg(pl.col('win').first()).collect())
    blue_n=blue_results.height;blue_wins=int(blue_results['win'].sum())
    blue=blue_wins/blue_n
    blue_posterior=(blue_wins+.5*side_prior_matches)/(blue_n+side_prior_matches)
    champ_ids=stats['champion_id'].unique().sort().to_list()
    index={(cid,role):i*5+j for i,cid in enumerate(champ_ids) for j,role in enumerate(ROLES)}
    n_nodes=len(champ_ids)*5; shape=(len(champ_ids),5)
    counts=np.zeros(n_nodes,dtype=np.int64); wins=counts.copy()
    comp=np.full((n_nodes,len(COMPOSITION)),np.nan)
    for row in stats.iter_rows(named=True):
        k=index[(row['champion_id'],row['role'])]; counts[k]=row['n'];wins[k]=row['wins']
        comp[k]=[np.nan if row[c] is None else row[c] for c in COMPOSITION]
    popularity_counts=np.zeros(n_nodes,dtype=np.int64)
    for row in regional.filter(pl.col('role').is_in(ROLES)).group_by(keys).len().collect().iter_rows(named=True):
        popularity_counts[index[(row['champion_id'],row['role'])]]=row['len']
    # Only cohort accounts have observed tiers. Other participants remain explicitly unknown.
    tier_counts=np.zeros((n_nodes,3),dtype=np.int64);tier_wins=np.zeros_like(tier_counts)
    classified=valid
    if cohort_path is not None:
        cohort=pl.scan_parquet(cohort_path).select('puuid','tier').unique('puuid')
        classified=valid.join(cohort,on='puuid',how='left')
    else:
        classified=valid.with_columns(pl.lit(None,dtype=pl.String).alias('tier'))
    by_tier=(classified.with_columns(pl.when(pl.col('tier').is_in(['MASTER','GRANDMASTER','CHALLENGER'])).then(0)
        .when(pl.col('tier')=='DIAMOND').then(1).otherwise(2).alias('tier_index'))
        .group_by(keys+['tier_index']).agg(pl.len().alias('n'),pl.col('win').sum().alias('wins')).collect())
    for row in by_tier.iter_rows(named=True):
        k=index[(row['champion_id'],row['role'])];t=row['tier_index']
        tier_counts[k,t]=row['n'];tier_wins[k,t]=row['wins']
    tier_wr=np.divide(tier_wins,tier_counts,out=np.full_like(tier_wins,total,dtype=float),where=tier_counts>0)
    wr=hierarchical_strength(tier_counts[:,0],tier_wr[:,0],tier_wr[:,1],total,n_diamond=tier_counts[:,1],
        n_unknown=tier_counts[:,2],p_unknown=tier_wr[:,2],k0=base_prior_mass,k1_cap=diamond_prior_cap,baseline=total)
    posterior_mass=tier_counts[:,0]+tier_counts[:,2]+np.minimum(tier_counts[:,1],diamond_prior_cap)+base_prior_mass
    posterior_std=np.sqrt(wr*(1-wr)/(posterior_mass+1))
    logit=lambda p:np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
    base=logit(wr)-logit(total)
    # Full cross-role opposition and same-team pairs from the same training matches.
    pairing=valid.select('match_id','team_id','champion_id','role','win')
    pairs=pairing.join(pairing,on='match_id',suffix='_other').filter(
        (pl.col('champion_id')!=pl.col('champion_id_other')) | (pl.col('role')!=pl.col('role_other')))
    pair_stats=(pairs.with_columns((pl.col('team_id')==pl.col('team_id_other')).alias('ally'))
        .group_by(['champion_id','role','champion_id_other','role_other','ally'])
        .agg(pl.len().alias('n'),pl.col('win').sum().alias('wins')).collect())
    opponent_n=np.zeros((n_nodes,n_nodes),dtype=np.int64); ally_n=opponent_n.copy()
    opponent_delta=np.zeros((n_nodes,n_nodes)); ally_delta=opponent_delta.copy()
    for row in pair_stats.iter_rows(named=True):
        a=index[(row['champion_id'],row['role'])]; b=index[(row['champion_id_other'],row['role_other'])]
        n=row['n']; p=(row['wins']+prior_strength*total)/(n+prior_strength)
        baseline=base[a]+base[b] if row['ally'] else base[a]-base[b]
        delta=(logit(p)-logit(total)-baseline)*n/(n+pair_shrinkage)
        (ally_n if row['ally'] else opponent_n)[a,b]=n
        (ally_delta if row['ally'] else opponent_delta)[a,b]=delta
    # Conditional duration WR is descriptive; duration is an outcome, not known at draft.
    curve=(valid.with_columns(pl.when(pl.col('duration_s')<900).then(0).when(pl.col('duration_s')<1500).then(1).otherwise(2).alias('phase_bin'))
        .group_by(keys+['phase_bin']).agg(pl.len().alias('n'),pl.col('win').mean().alias('wr')).collect())
    curve_n=np.zeros((n_nodes,3),dtype=np.int64); curve_wr=np.full((n_nodes,3),np.nan)
    for row in curve.iter_rows(named=True):
        k=index[(row['champion_id'],row['role'])]; b=row['phase_bin'];curve_n[k,b]=row['n'];curve_wr[k,b]=row['wr']
    exp=prior_experience(valid).with_columns((pl.col('prior_games')>=otp_min_games).alias('experienced'))
    otp=exp.group_by(keys+['experienced']).agg(pl.len().alias('n'),pl.col('win').sum().alias('wins')).collect()
    otp_n=np.zeros((n_nodes,2),dtype=np.int64); otp_wr=np.full((n_nodes,2),np.nan)
    for row in otp.iter_rows(named=True):
        k=index[(row['champion_id'],row['role'])]; b=int(row['experienced']);otp_n[k,b]=row['n'];otp_wr[k,b]=(row['wins']+prior_strength*total)/(row['n']+prior_strength)
    gd_mean=np.full(n_nodes,np.nan);gd_std=gd_mean.copy();gd_n=np.zeros(n_nodes,dtype=np.int64)
    if timelines_path:
        timeline=pl.scan_parquet(str(timelines_path)).select('match_id','puuid','gd_15').unique(subset=['match_id','puuid'])
        gd=(valid.join(timeline,on=['match_id','puuid'],how='left').group_by(keys)
            .agg(pl.col('gd_15').mean().alias('mean'),pl.col('gd_15').std().alias('std'),pl.col('gd_15').count().alias('n')).collect())
        for row in gd.iter_rows(named=True):
            k=index[(row['champion_id'],row['role'])]; gd_n[k]=row['n'];gd_mean[k]=np.nan if row['mean'] is None else row['mean'];gd_std[k]=np.nan if row['std'] is None else row['std']
    gd_expected=gd_mean*np.divide(gd_n,gd_n+gd15_prior_observations,
                                  out=np.zeros(n_nodes),where=(gd_n+gd15_prior_observations)>0)
    arrays=dict(champion_ids=np.array(champ_ids,dtype=np.int64),roles=np.array(ROLES),games=counts.reshape(shape),wins=wins.reshape(shape),
        base_wr=wr.reshape(shape),base_logit=base.reshape(shape),popularity_games=popularity_counts.reshape(shape),
        role_probability=(popularity_counts.reshape(shape)+1)/(popularity_counts.reshape(shape).sum(axis=1,keepdims=True)+5),
        base_posterior_mass=posterior_mass.reshape(shape),base_std=posterior_std.reshape(shape),
        tier_counts=tier_counts.reshape((*shape,3)),tier_wins=tier_wins.reshape((*shape,3)),
        composition=comp.reshape((*shape,len(COMPOSITION))),opponent_n=opponent_n,opponent_delta=opponent_delta,
        ally_n=ally_n,ally_delta=ally_delta,gd15_mean=gd_mean.reshape(shape),gd15_expected=gd_expected.reshape(shape),gd15_std=gd_std.reshape(shape),gd15_n=gd_n.reshape(shape),
        duration_wr=curve_wr.reshape((*shape,3)),duration_n=curve_n.reshape((*shape,3)),
        otp_skew=(otp_wr[:,1]-otp_wr[:,0]).reshape(shape),otp_n=otp_n.reshape((*shape,2)))
    output.mkdir(parents=True,exist_ok=True)
    atomic_parquet(splits,output/'splits.parquet')
    atomic_parquet(prior_experience(valid).collect(),output/'training_observations.parquet')
    feature_rows=[]
    for (cid,role),k in index.items():
        feature_rows.append(dict(champion_id=cid,role=role,base_wr=float(wr[k]),base_logit=float(base[k]),
                                 expected_gd15=None if np.isnan(gd_expected[k]) else float(gd_expected[k]),training_n=int(counts[k])))
    feature_table=pl.DataFrame(feature_rows)
    # Later blocks carry labels separately from an explicit draft-feature allowlist.
    later=(assigned.filter((pl.col('split')!='matrix_train') & ~pl.col('purged_overlap'))
           .select('match_id','platform','region','participant_id','team_id','champion_id','role','game_start_ms','split',pl.col('win').alias('target_win'))
           .join(feature_table.lazy(),on=keys,how='left').with_columns(pl.col('base_wr').fill_null(total),
               pl.col('base_logit').fill_null(0),pl.col('training_n').fill_null(0)).collect())
    atomic_parquet(later,output/'evaluation_features.parquet')
    # Identifiers are kept in a separate evaluation-only file, never a model feature.
    players=(assigned.filter((pl.col('split')!='matrix_train') & ~pl.col('purged_overlap'))
        .select('match_id','participant_id',pl.col('puuid').map_elements(
            lambda p:hashlib.sha256(('cluster-v1:'+p).encode()).hexdigest(),return_dtype=pl.String).alias('player_key')).collect())
    atomic_parquet(players,output/'evaluation_players.parquet')
    fd,name=tempfile.mkstemp(dir=output,suffix='.npz');os.close(fd)
    try:
        np.savez_compressed(name,**arrays);os.replace(name,output/'engine_cache.npz')
    finally: Path(name).unlink(missing_ok=True)
    meta=dict(schema_version=4,patch=patch,created_at=datetime.now(timezone.utc).isoformat(),
        tier_baseline_wr=float(total),side_bias_logit=float(logit(blue_posterior)),
        side_bias_raw_logit=float(logit(blue)),side_blue_games=blue_n,side_blue_wins=blue_wins,
        side_blue_raw_wr=blue,side_blue_posterior_wr=blue_posterior,champion_ids_order=champ_ids,roles_order=ROLES,
        pair_index='champion_index * 5 + role_index',composition_columns=COMPOSITION,
        training_cutoff_ms=split_meta['cutoffs_ms'][0],split=split_meta,aggregate_scope='matrix_train_only',
        rank_semantics='cohort_rank_at_collection_not_historical_match_rank',
        region_policy=dict(priority_platforms=priority,aggregate_scope='selected_regions_matrix_train' if matrix_platforms else 'all_regions_matrix_train',
            matrix_platforms=matrix_platforms,matrix_matches=int(train.select(pl.col('match_id').n_unique()).collect().item()),
            training_platforms=sorted(observed_platforms),side_and_popularity='EU then NA then available regions',
            test_not_before_ms=test_not_before_ms),
        tier_order=['observed_master_plus','observed_diamond','unknown'],
        cohort_sha256=hashlib.sha256(cohort_path.read_bytes()).hexdigest() if cohort_path else None,
        tier_observations=tier_counts.sum(axis=0).tolist(),
        artifact_sha256=hashlib.sha256((output/'engine_cache.npz').read_bytes()).hexdigest(),
        draft_feature_columns=['base_wr','base_logit','expected_gd15','training_n'],target_column='target_win',
        smoothing=dict(prior_strength=prior_strength,pair_shrinkage=pair_shrinkage,
                       side_prior_matches=side_prior_matches,gd15_prior_observations=gd15_prior_observations),otp_min_prior_games=otp_min_games,
        limitations=['duration_wr is conditional descriptive WR, not a causal power curve',
            'OTP skew measures observed prior experience only; missing group yields NaN',
            'GD15 is a frozen champion/role expectation, not a calibrated draft regression',
            'No calibrated win prediction or personal matchup offset is implemented in Phase 2',
            'Later-block features use frozen oldest-block aggregates; matrix_train rows require chronological OOF before reuse in ML'])
    meta['smoothing'].update(base_prior_mass=base_prior_mass,diamond_prior_cap=diamond_prior_cap,
                            unknown_tier_policy='observed cohort-match evidence, never relabelled Master or Diamond',previous_patch_mass=0)
    write_json(output/'metadata.json',meta)
    return meta

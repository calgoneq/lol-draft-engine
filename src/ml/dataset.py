"""Read one chronological block at a time; labels never enter the feature builder."""
from dataclasses import dataclass, replace
from src.common.regions import with_regions

import numpy as np
import polars as pl

from src.common.types import Role
from src.ml.features import component_matrix, aggregate_features


@dataclass
class Examples:
    own: np.ndarray
    enemy: np.ndarray
    y: np.ndarray
    start: np.ndarray
    end: np.ndarray
    ids: list[str]
    components: np.ndarray
    features: np.ndarray
    feature_names: list[str]
    excluded: int
    platforms: np.ndarray | None = None
    sample_weight: np.ndarray | None = None
    players: np.ndarray | None = None


def load_examples(model,artifact_dir,split,*,regional_settings=None):
    if split not in ('weight_train','calibration','test'):
        raise ValueError('Matrix-training matches cannot be reused for fitting weights or residuals')
    rows=(with_regions(pl.scan_parquet(artifact_dir/'evaluation_features.parquet')).filter(pl.col('split')==split)
          .select('match_id','platform','team_id','champion_id','role','game_start_ms','target_win').collect())
    intervals=pl.read_parquet(artifact_dir/'splits.parquet').filter((pl.col('split')==split)&~pl.col('purged_overlap'))
    groups={key[0]:group for key,group in rows.partition_by('match_id',as_dict=True).items()}
    roles={r.value:i for i,r in enumerate(Role)}
    own=[];enemy=[];labels=[];starts=[];ends=[];ids=[];platforms=[];excluded=0
    for entry in intervals.sort(['game_start_ms','match_id']).iter_rows(named=True):
        group=groups.get(entry['match_id'])
        if group is None or group.height!=10:
            excluded+=1;continue
        lineup=np.zeros((2,5),dtype=int);seen=set();outcome={};valid=True
        for row in group.iter_rows(named=True):
            team={100:0,200:1}.get(row['team_id']);role=roles.get(row['role'])
            if team is None or role is None or (team,role) in seen:
                valid=False;break
            seen.add((team,role));lineup[team,role]=model.data.node(row['champion_id'],role)
            outcome.setdefault(team,set()).add(bool(row['target_win']))
        if not valid or not lineup.all() or any(len(v)!=1 for v in outcome.values()) or len(outcome)!=2:
            excluded+=1;continue
        if outcome[0]==outcome[1]:raise ValueError('Inconsistent match outcomes')
        own.append(lineup[0]);enemy.append(lineup[1]);labels.append(float(next(iter(outcome[0]))))
        starts.append(entry['game_start_ms']);ends.append(entry['game_end_ms']);ids.append(entry['match_id']);platforms.append(group['platform'][0])
    if not ids:raise ValueError('No complete five-role drafts in '+split)
    own=np.array(own);enemy=np.array(enemy)
    features,names=aggregate_features(model,own,enemy)
    sample_weight=np.ones(len(ids))
    if regional_settings is not None:
        for i,p in enumerate(platforms):
            sample_weight[i]=(regional_settings.region_weight_eu if p in ('eun1','euw1') else
                regional_settings.region_weight_na if p=='na1' else
                regional_settings.region_weight_asia if p in ('kr','jp1') else regional_settings.region_weight_other)
    players=None
    if (artifact_dir/'evaluation_players.parquet').exists():
        membership=pl.scan_parquet(artifact_dir/'evaluation_players.parquet').filter(pl.col('match_id').is_in(ids)).sort('participant_id').group_by('match_id').agg(pl.col('player_key')).collect()
        mapping=dict(membership.iter_rows())
        if any(len(mapping.get(mid,[]))!=10 or len(set(mapping[mid]))!=10 for mid in ids):
            raise ValueError('Ten distinct evaluation-only player keys are required per match')
        players=np.array([mapping[mid] for mid in ids])
    return Examples(own,enemy,np.array(labels),np.array(starts),np.array(ends),ids,
                    component_matrix(model,own,enemy),features,names,excluded,np.array(platforms),sample_weight,players)


def take_examples(data, indices):
    indices=np.asarray(indices)
    if indices.dtype==bool:indices=np.flatnonzero(indices)
    return replace(data,own=data.own[indices],enemy=data.enemy[indices],y=data.y[indices],
        start=data.start[indices],end=data.end[indices],ids=[data.ids[i] for i in indices],
        components=data.components[indices],features=data.features[indices],
        platforms=None if data.platforms is None else data.platforms[indices],
        sample_weight=None if data.sample_weight is None else data.sample_weight[indices],
        players=None if data.players is None else data.players[indices])

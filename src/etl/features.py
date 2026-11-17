"""MATCH-V5 normalization; observed post-game fields are never live draft inputs."""
from __future__ import annotations

import math
import re

import polars as pl

from src.common.types import Role
from src.common.regions import PLATFORMS, match_platform

GAME_SCHEMA = {
    'platform':pl.String, 'region':pl.String, 'match_id':pl.String, 'puuid':pl.String, 'participant_id':pl.Int64, 'team_id':pl.Int64,
    'champion_id':pl.Int64, 'role':pl.String, 'enemy_champion_id':pl.Int64, 'role_reliable':pl.Boolean,
    'patch':pl.String, 'game_start_ms':pl.Int64, 'game_end_ms':pl.Int64, 'duration_s':pl.Int64,
    'win':pl.Boolean, 'queue_id':pl.Int64, 'map_id':pl.Int64,
    'damage_ad_share':pl.Float64, 'damage_ap_share':pl.Float64, 'damage_true_share':pl.Float64,
    'frontline_per_min':pl.Float64, 'hard_cc_per_min':pl.Float64,
    'cs':pl.Int64, 'gold_earned':pl.Int64,
}
TIMELINE_SCHEMA = {
    'platform':pl.String, 'region':pl.String, 'match_id':pl.String, 'puuid':pl.String, 'participant_id':pl.Int64, 'opponent_participant_id':pl.Int64,
    'timeline_status':pl.String, 'extractor_version':pl.Int64, 'quality_flags':pl.List(pl.String),
    **{f'{key}_{minute}': dtype for minute in (10,15) for key,dtype in (
        ('snapshot_ms',pl.Int64),('offset_ms',pl.Int64),('cs',pl.Int64),('gd',pl.Int64),('xpd',pl.Int64),('team_gd',pl.Int64))},
}


def number(value):
    return value if isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) else None


def canonical_role(value):
    return Role.from_lcu(value) if isinstance(value,str) else None


def object_or_empty(value):
    return value if isinstance(value,dict) else {}


def patch_of(version: str) -> str:
    match = re.match(r'^(\d+)\.(\d+)(?:\.|$)', str(version))
    if not match:
        raise ValueError('Invalid game patch')
    return f'{int(match[1])}.{int(match[2])}'


def match_rejection(data: dict, *, start_ms: int, end_ms: int, queue: int = 420, patch: str | None = None) -> str | None:
    try:
        info = data['info']; participants = info['participants']
        if info['queueId'] != queue or info['mapId'] != 11:
            return 'queue_or_map'
        if not start_ms <= info['gameStartTimestamp'] <= end_ms:
            return 'time_window'
        if info['gameDuration'] < 300 or any(p.get('gameEndedInEarlySurrender') is True for p in participants):
            return 'remake'
        if info['gameEndTimestamp'] < info['gameStartTimestamp'] or info['gameEndTimestamp'] > end_ms:
            return 'unfinished_or_future'
        version = patch_of(info['gameVersion'])
        if patch and version != patch_of(patch):
            return 'patch'
        if len(participants) != 10 or len({p['participantId'] for p in participants}) != 10:
            return 'incomplete_participants'
        if len({p['puuid'] for p in participants}) != 10:
            return 'incomplete_participants'
        for team in (100,200):
            players = [p for p in participants if p['teamId'] == team]
            if len(players) != 5 or any(not p['puuid'] or p['championId'] <= 0 or not isinstance(p['win'],bool) for p in players):
                return 'incomplete_participants'
            if len({p['win'] for p in players}) != 1:
                return 'inconsistent_outcome'
        if sum(p['win'] for p in participants) != 5:
            return 'inconsistent_outcome'
    except (KeyError,TypeError,ValueError):
        return 'malformed_match'
    return None


def flatten_match(data: dict) -> list[dict]:
    info, match_id = data['info'], data['metadata']['matchId']
    players = info['participants']; duration = int(info['gameDuration'])
    result = []
    for p in players:
        role = canonical_role(p.get('teamPosition'))
        others = [q for q in players if q['teamId'] != p['teamId'] and role and canonical_role(q.get('teamPosition')) == role]
        own = [q for q in players if q['teamId'] == p['teamId'] and role and canonical_role(q.get('teamPosition')) == role]
        reliable = len(others) == len(own) == 1
        damage = [number(p.get(k)) for k in ('physicalDamageDealtToChampions','magicDamageDealtToChampions','trueDamageDealtToChampions')]
        total = sum(damage) if all(x is not None for x in damage) else 0
        shares = [x / total if total else None for x in damage]
        taken, mitigated = number(p.get('totalDamageTaken')), number(p.get('damageSelfMitigated'))
        immobilizations = number(object_or_empty(p.get('challenges')).get('enemyChampionImmobilizations'))
        result.append(dict(
            match_id=match_id, platform=match_platform(match_id), region=PLATFORMS[match_platform(match_id)], puuid=p['puuid'], participant_id=p['participantId'],team_id=p['teamId'],champion_id=p['championId'],
            role=role.value if role else None, enemy_champion_id=others[0]['championId'] if reliable else None,role_reliable=reliable,
            patch=patch_of(info['gameVersion']),game_start_ms=info['gameStartTimestamp'],game_end_ms=info['gameEndTimestamp'],duration_s=duration,
            win=p['win'],queue_id=info['queueId'],map_id=info['mapId'],
            damage_ad_share=shares[0],damage_ap_share=shares[1],damage_true_share=shares[2],
            frontline_per_min=(taken+mitigated)*60/duration if taken is not None and mitigated is not None else None,
            hard_cc_per_min=immobilizations*60/duration if immobilizations is not None else None,
            cs=int((number(p.get('totalMinionsKilled')) or 0)+(number(p.get('neutralMinionsKilled')) or 0)), gold_earned=number(p.get('goldEarned')),
        ))
    return result


def extract_timeline(data: dict, timeline: dict | None, *, tolerance_ms: int = 5000, missing_status: str = 'missing') -> list[dict]:
    players = flatten_match(data)
    info = object_or_empty(object_or_empty(timeline).get('info'))
    frames = info.get('frames') or []
    valid = isinstance(frames,list) and all(isinstance(f,dict) for f in frames)
    if not valid:
        frames = []
    frames = [f for f in frames if number(f.get('timestamp')) is not None and isinstance(f.get('participantFrames'),dict)]
    if timeline and object_or_empty(object_or_empty(timeline).get('metadata')).get('matchId') != data['metadata']['matchId']:
        frames = []
    result = []
    for p in players:
        opponents = [q for q in players if q['team_id'] != p['team_id'] and p['role_reliable'] and q['role'] == p['role']]
        opponent = opponents[0] if len(opponents)==1 else None
        row = {k:None for k in TIMELINE_SCHEMA}
        flags = []
        if opponent is None:
            flags.append('ambiguous_role')
        row.update(platform=p['platform'],region=p['region'],match_id=p['match_id'],puuid=p['puuid'],participant_id=p['participant_id'],
                   opponent_participant_id=opponent['participant_id'] if opponent else None,
                   timeline_status='available' if frames else missing_status if timeline is None else 'invalid',extractor_version=1)
        for minute in (10,15):
            target = minute*60000
            if p['duration_s']*1000 < target:
                flags.append(f'ended_before_{minute}'); continue
            frame = min(frames,key=lambda f:abs(f['timestamp']-target)) if frames else None
            if frame is None or abs(frame['timestamp']-target)>tolerance_ms:
                flags.append(f'missing_frame_{minute}'); continue
            row[f'snapshot_ms_{minute}'] = frame['timestamp']; row[f'offset_ms_{minute}'] = frame['timestamp']-target
            pf = frame['participantFrames']; mine = object_or_empty(pf.get(str(p['participant_id'])))
            enemy = object_or_empty(pf.get(str(opponent['participant_id']))) if opponent else {}
            minions, jungle = number(mine.get('minionsKilled')), number(mine.get('jungleMinionsKilled'))
            if minions is not None and jungle is not None:
                row[f'cs_{minute}'] = minions+jungle
            for dest, field in (('gd','totalGold'),('xpd','xp')):
                a,b = number(mine.get(field)), number(enemy.get(field))
                if a is not None and b is not None:
                    row[f'{dest}_{minute}'] = a-b
            golds = [number(object_or_empty(pf.get(str(q['participant_id']))).get('totalGold')) for q in players]
            if all(g is not None for g in golds):
                row[f'team_gd_{minute}'] = sum(g if q['team_id']==p['team_id'] else -g for q,g in zip(players,golds))
            if any(row[f'{k}_{minute}'] is None for k in ('cs','gd','xpd','team_gd')):
                flags.append(f'incomplete_frame_{minute}')
        flags.append('role_counterpart_not_observed_lane')
        row['quality_flags'] = flags
        result.append(row)
    return result


def frame_of(rows: list[dict], schema: dict) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=schema, strict=False)

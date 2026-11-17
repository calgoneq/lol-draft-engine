"""Descriptive champion/role lane observations, computed once at startup."""
from collections import defaultdict
from math import isfinite

from src.common.types import Role


def unique_rows(rows):
    """Collapse identical duplicates and discard conflicting records."""
    indexed = {}
    conflicts = set()
    for row in rows:
        key = (row['match_id'], row['puuid'])
        if key in indexed and indexed[key] != row:
            conflicts.add(key)
        indexed[key] = row
    return {key: row for key, row in indexed.items() if key not in conflicts}


def lane_observations(games, timelines, *, as_of_ms, max_history_days=90, tolerance_ms=5000):
    """Join exact participants and keep completed ranked games with a valid @15 frame."""
    timeline_by_game = unique_rows(timelines)
    accepted = []
    for key, game in unique_rows(games).items():
        age = (as_of_ms - game['game_start_ms']) / 86400000
        if not (0 <= age <= max_history_days and game['game_end_ms'] < as_of_ms):
            continue
        if (game.get('queue_id') != 420 or game.get('map_id') != 11 or game.get('duration_s', 0) < 900
                or not game.get('role_reliable') or game.get('role') not in Role._value2member_map_):
            continue
        timeline = timeline_by_game.get(key)
        if not timeline or timeline.get('participant_id') != game.get('participant_id'):
            continue
        if timeline.get('timeline_status') != 'available' or timeline.get('opponent_participant_id') is None:
            continue
        value, timestamp, offset = (timeline.get(name) for name in ('gd_15', 'snapshot_ms_15', 'offset_ms_15'))
        if any(not isinstance(v, (int, float)) or isinstance(v, bool) or not isfinite(v)
               for v in (value, timestamp, offset)):
            continue
        if abs(timestamp - 900000) > tolerance_ms or offset != timestamp - 900000:
            continue
        if timestamp > game['duration_s'] * 1000:
            continue
        accepted.append(dict(game, gd_15=float(value), team_gd_15=timeline.get('team_gd_15')))
    return sorted(accepted, key=lambda row: (row['game_start_ms'], row['match_id']))


class PersonalLaneProfile:
    def __init__(self, observations=(), *, window_days=90):
        self.window_days = window_days
        groups = defaultdict(list)
        for row in observations:
            groups[(int(row['champion_id']), row['role'])].append(row['gd_15'])
        self.stats = {
            key: dict(personal_gd15=sum(values) / len(values), personal_gd15_n=len(values))
            for key, values in groups.items()
        }

    def get(self, champion_id, role):
        return self.stats.get((int(champion_id), str(role)), dict(personal_gd15=None, personal_gd15_n=0))

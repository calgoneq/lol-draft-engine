"""Eligibility and comfort only; never modifies win probabilities or Bayes weights."""
from collections import Counter

from src.common.types import Role


class ActivityGate:
    def __init__(self,rows=(),*,as_of_ms,settings,primary_role):
        self.settings=settings;self.primary_role=primary_role;self.counts=Counter()
        seen=set()
        for row in rows:
            key=(row['match_id'],row.get('puuid'))
            if key in seen:continue
            seen.add(key)
            age=(as_of_ms-row['game_start_ms'])/86400000
            if 0<=age<=settings.recency_window_days and row['game_end_ms']<as_of_ms and row.get('role'):
                self.counts[(int(row['champion_id']),Role(row['role']))]+=1

    def status(self,champion_id,role):
        n=self.counts[(int(champion_id),Role(role))]
        return dict(recent_games=n,recently_practiced=n>=self.settings.recency_min_games)

    def entry(self,entry):
        result=self.status(entry.champion_id,entry.role)
        pinned=entry.pinned and entry.role==self.primary_role
        active=entry.enabled and (result['recently_practiced'] or pinned)
        stale=not result['recently_practiced']
        return dict(**result,active=active,pinned=pinned,low_recent_activity=stale,
            effective_comfort=entry.comfort_weight*(self.settings.recency_pinned_comfort_factor if stale and pinned else 1),
            label='mało grane ostatnio' if stale and pinned else 'inactive_recent_history' if stale else 'active')

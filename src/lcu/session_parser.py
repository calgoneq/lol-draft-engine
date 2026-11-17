"""Pure normalization and stateful lock history for the local champ-select API."""
from __future__ import annotations

import hashlib
import json
from typing import Any

from src.common.types import DraftAction, DraftState, PickRecord, PlayerSlot, Role, SwapRequest, TeamSide


class SessionParseError(ValueError):
    pass


def integer(value: Any, default: int = 0) -> int:
    # JSON booleans must not become champion/cell IDs.
    return value if isinstance(value, int) and not isinstance(value, bool) else default


def object_or_empty(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def list_or_empty(value: Any) -> list:
    return value if isinstance(value, list) else []


def _side(value: Any) -> TeamSide | None:
    return {1: TeamSide.BLUE, 100: TeamSide.BLUE, 2: TeamSide.RED, 200: TeamSide.RED}.get(integer(value))


def _opposite(side: TeamSide) -> TeamSide:
    return TeamSide.RED if side == TeamSide.BLUE else TeamSide.BLUE


def _swaps(raw: Any) -> list[SwapRequest]:
    return sorted([
        SwapRequest(id=item['id'], cell_id=integer(item.get('cellId'), -1),
                    state=item.get('state') if isinstance(item.get('state'), str) else 'UNKNOWN')
        for item in list_or_empty(raw)
        if isinstance(item, dict) and integer(item.get('id'), -1) >= 0
    ], key=lambda item: item.id)


def _infer_side(raw: dict, state: DraftState) -> tuple[TeamSide | None, str]:
    evidence = set()
    for team_key, invert in (('myTeam', False), ('theirTeam', True)):
        for slot in list_or_empty(raw.get(team_key)):
            side = _side(object_or_empty(slot).get('team'))
            if side is not None:
                evidence.add(_opposite(side) if invert else side)
    if len(evidence) > 1:
        state.warnings.append('conflicting_team_sides')
        return None, 'unknown'
    if evidence:
        return evidence.pop(), 'team'
    # First pick belongs to Blue only in confirmed standard, sequential ranked draft.
    if state.queue_id in (420, 440) and not raw.get('hasSimultaneousPicks'):
        for group in state.actions:
            picks = [a for a in group if a.type == 'pick']
            if picks:
                if len(picks) == 1 and picks[0].is_ally_action is not None:
                    return (TeamSide.BLUE if picks[0].is_ally_action else TeamSide.RED), 'first_pick'
                break
    state.warnings.append('unknown_team_side')
    return None, 'unknown'


def semantic_hash(state: DraftState) -> str:
    body = state.model_dump(mode='json', exclude={'counter', 'last_update_hash'})
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def parse_session(raw: dict[str, Any], gameflow: dict[str, Any] | None = None) -> DraftState:
    """Normalize visible draft facts. Identity/chat data is deliberately not consumed."""
    if not isinstance(raw, dict) or not isinstance(raw.get('myTeam'), list) or not isinstance(raw.get('theirTeam'), list):
        raise SessionParseError('Champ-select payload is missing team lists')
    game_data = object_or_empty(object_or_empty(gameflow).get('gameData'))
    queue = integer(object_or_empty(game_data.get('queue')).get('id'), -1)
    timer = object_or_empty(raw.get('timer'))
    phase = timer.get('phase') if isinstance(timer.get('phase'), str) else 'WAITING'
    state = DraftState(
        is_in_champ_select=True, game_id=max(0, integer(raw.get('gameId')) or integer(game_data.get('gameId'))),
        queue_id=queue if queue >= 0 else None, phase=phase,
        local_player_cell_id=integer(raw.get('localPlayerCellId'), -1), counter=integer(raw.get('counter')),
        pick_order_swaps=_swaps(raw.get('pickOrderSwaps')), trades=_swaps(raw.get('trades')),
    )
    seen_cells = set()
    for team_key, target in (('myTeam', state.my_team), ('theirTeam', state.their_team)):
        for value in raw[team_key]:
            item = object_or_empty(value)
            cell_id = integer(item.get('cellId'), -1)
            if cell_id < 0 or cell_id in seen_cells:
                state.warnings.append('invalid_or_duplicate_cell')
                continue
            seen_cells.add(cell_id)
            role = item.get('assignedPosition')
            role = Role.from_lcu(role) if isinstance(role, str) else None
            pick_order = integer(item.get('pickOrder'), -1)
            target.append(PlayerSlot(
                cell_id=cell_id, champion_id=max(0, integer(item.get('championId'))),
                hover_champion_id=max(0, integer(item.get('championPickIntent'))), assigned_position=role,
                spell1_id=max(0, integer(item.get('spell1Id'))), spell2_id=max(0, integer(item.get('spell2Id'))),
                is_local_player=team_key == 'myTeam' and cell_id == state.local_player_cell_id,
                pick_order=pick_order if pick_order >= 0 else None,
            ))
        target.sort(key=lambda slot: slot.cell_id)
    ally_ids, enemy_ids = {p.cell_id for p in state.my_team}, {p.cell_id for p in state.their_team}
    seen_actions = set()
    for order, raw_group in enumerate(list_or_empty(raw.get('actions'))):
        group = []
        for value in list_or_empty(raw_group):
            item = object_or_empty(value)
            action_id = integer(item.get('id'), -1)
            if item.get('type') not in ('pick', 'ban') or action_id < 0 or action_id in seen_actions:
                state.warnings.append('unsupported_or_duplicate_action')
                continue
            seen_actions.add(action_id)
            actor = integer(item.get('actorCellId'), -1)
            ally = item.get('isAllyAction')
            if not isinstance(ally, bool):
                ally = True if actor in ally_ids else False if actor in enemy_ids else None
            group.append(DraftAction(
                id=action_id, actor_cell_id=actor, champion_id=max(0, integer(item.get('championId'))),
                type=item['type'], completed=item.get('completed') is True,
                is_in_progress=item.get('isInProgress') is True, is_ally_action=ally, order=order,
            ))
        state.actions.append(sorted(group, key=lambda a: a.id))
    picks_by_cell = {a.actor_cell_id: a for group in state.actions for a in group if a.type == 'pick'}
    for slot in state.my_team + state.their_team:
        action = picks_by_cell.get(slot.cell_id)
        if action and action.champion_id and (action.completed or action.is_in_progress):
            # FINALIZATION team champion IDs are authoritative after a champion trade.
            if not slot.champion_id:
                slot.champion_id = action.champion_id
            slot.is_locked = action.completed
        if phase == 'FINALIZATION' and slot.champion_id:
            slot.is_locked = True
    for slot in state.my_team:
        if slot.is_local_player:
            state.local_role = slot.assigned_position
            break
    else:
        state.warnings.append('local_player_not_present')
    bans = object_or_empty(raw.get('bans'))
    for field, target in (('myTeamBans', state.my_bans), ('theirTeamBans', state.their_bans)):
        target.extend(sorted({integer(v) for v in list_or_empty(bans.get(field)) if integer(v) > 0}))
    for group in state.actions:
        for action in group:
            if action.type == 'ban' and action.completed and action.champion_id and action.is_ally_action is not None:
                target = state.my_bans if action.is_ally_action else state.their_bans
                if action.champion_id not in target:
                    target.append(action.champion_id)
    state.my_bans.sort()
    state.their_bans.sort()
    state.my_side, state.side_source = _infer_side(raw, state)
    state.warnings = sorted(set(state.warnings))
    state.last_update_hash = semantic_hash(state)
    return state


class DraftTracker:
    """Separate original lock events from mutable slots/actions after trades."""
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._last: DraftState | None = None
        self._history: dict[int, PickRecord] = {}
        self._complete = False

    def update(self, raw: dict, gameflow: dict | None = None) -> DraftState:
        state = parse_session(raw, gameflow)
        previous = self._last
        completed = [a for group in state.actions for a in group if a.type == 'pick' and a.completed and a.champion_id]
        fresh = previous is None or (
            state.game_id and previous.game_id and state.game_id != previous.game_id
        ) or (state.phase == 'PLANNING' and previous.phase != 'PLANNING') or (
            bool(self._history) and not completed and state.phase != 'FINALIZATION'
        )
        if fresh:
            self._history = {}
            # Attaching mid-draft can reconstruct action order, not guarantee prior history.
            self._complete = not completed
        for action in completed:
            if action.id not in self._history:
                self._history[action.id] = PickRecord(
                    action_id=action.id, actor_cell_id=action.actor_cell_id, champion_id=action.champion_id,
                    order=action.order, is_ally_action=action.is_ally_action,
                )
        state.pick_history = sorted(self._history.values(), key=lambda item: (item.order, item.action_id))
        state.history_complete = self._complete
        state.last_update_hash = semantic_hash(state)
        self._last = state
        return state

"""Allowlisted anonymous captures and offline replay of the same polling states."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from src.common.types import Role
from src.lcu.connector import LcuSnapshot
from src.lcu.session_parser import DraftTracker, integer, list_or_empty, object_or_empty

GAMEFLOW_PHASES = {
    'None', 'Lobby', 'Matchmaking', 'ReadyCheck', 'ChampSelect', 'GameStart', 'InProgress',
    'Reconnect', 'WaitingForStats', 'PreEndOfGame', 'EndOfGame', 'TerminatedInError',
    'FailedToLaunch', 'CheckedIntoTournament', 'Unknown',
}
DRAFT_PHASES = {'PLANNING', 'BAN_PICK', 'FINALIZATION', 'WAITING'}
SWAP_STATES = {'AVAILABLE', 'BUSY', 'INVALID', 'RECEIVED', 'SENT', 'ACCEPTED', 'DECLINED', 'CANCELLED', 'UNKNOWN'}


def _allowed_string(value: Any, allowed: set[str], default: str = 'UNKNOWN') -> str:
    return value if isinstance(value, str) and value in allowed else default


def _numbers(item: dict, fields: tuple[str, ...]) -> dict:
    return {k: integer(item[k]) for k in fields if k in item}


def anonymize_session(raw: dict, *, anonymous_game_id: int = 0) -> dict:
    """Copy allowed draft fields only. Unknown new API fields cannot leak identities."""
    out = _numbers(raw, ('localPlayerCellId', 'counter', 'recoveryCounter'))
    out['gameId'] = anonymous_game_id
    for key in ('hasSimultaneousBans', 'hasSimultaneousPicks', 'isCustomGame', 'isSpectating'):
        if key in raw:
            out[key] = raw[key] is True
    for team in ('myTeam', 'theirTeam'):
        out[team] = []
        for item in list_or_empty(raw.get(team)):
            if not isinstance(item, dict):
                continue
            player = _numbers(item, ('cellId', 'championId', 'championPickIntent', 'spell1Id', 'spell2Id', 'team', 'pickOrder'))
            role = item.get('assignedPosition')
            parsed = Role.from_lcu(role) if isinstance(role, str) else None
            player['assignedPosition'] = parsed.value.lower() if parsed else ''
            out[team].append(player)
    out['actions'] = []
    for raw_group in list_or_empty(raw.get('actions')):
        group = []
        for item in list_or_empty(raw_group):
            if not isinstance(item, dict) or item.get('type') not in ('pick', 'ban'):
                continue
            action = _numbers(item, ('id', 'actorCellId', 'championId', 'pickTurn'))
            action['type'] = item['type']
            for key in ('completed', 'isInProgress', 'isAllyAction'):
                if isinstance(item.get(key), bool):
                    action[key] = item[key]
            group.append(action)
        out['actions'].append(group)
    raw_bans = object_or_empty(raw.get('bans'))
    out['bans'] = {k: [integer(v) for v in list_or_empty(raw_bans.get(k))] for k in ('myTeamBans', 'theirTeamBans')}
    timer = object_or_empty(raw.get('timer'))
    out['timer'] = _numbers(timer, ('adjustedTimeLeftInPhase', 'internalNowInEpochMs', 'totalTimeInPhase'))
    out['timer']['phase'] = _allowed_string(timer.get('phase'), DRAFT_PHASES, 'WAITING')
    for key in ('pickOrderSwaps', 'trades'):
        out[key] = [
            {**_numbers(item, ('id', 'cellId')), 'state': _allowed_string(item.get('state'), SWAP_STATES)}
            for item in list_or_empty(raw.get(key)) if isinstance(item, dict)
        ]
    return out


class CaptureWriter:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open('x', encoding='utf-8')
        self._game_ids: dict[int, int] = {}

    def close(self) -> None:
        self._file.close()

    def write(self, snapshot: LcuSnapshot) -> None:
        flow = object_or_empty(snapshot.gameflow)
        game_data = object_or_empty(flow.get('gameData'))
        game_id = integer(object_or_empty(snapshot.session).get('gameId')) or integer(game_data.get('gameId'))
        anonymous_id = self._game_ids.setdefault(game_id, len(self._game_ids) + 1) if game_id > 0 else 0
        record = {
            'schema_version': 1, 'source': 'live_lcu',
            'captured_at': datetime.now(timezone.utc).isoformat(), 'status': snapshot.status,
            'gameflow': {
                'phase': _allowed_string(flow.get('phase'), GAMEFLOW_PHASES, 'Unknown'),
                'gameData': {'gameId': anonymous_id, 'queue': {'id': integer(object_or_empty(game_data.get('queue')).get('id'), -1)}},
            },
            'session': anonymize_session(snapshot.session, anonymous_game_id=anonymous_id) if snapshot.session is not None else None,
        }
        self._file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
        self._file.flush()


def replay(path: Path):
    """Read a synthetic JSON scenario or a captured JSONL sequence without networking."""
    if path.suffix == '.jsonl':
        with path.open(encoding='utf-8') as f:
            records = [json.loads(line) for line in f if line.strip()]
    else:
        document = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(document, dict) or document.get('source') not in ('synthetic', 'live_lcu') or document.get('schema_version') != 1:
            raise ValueError('Unsupported fixture schema or missing provenance')
        records = document.get('frames')
        if not isinstance(records, list):
            raise ValueError('Fixture frames must be a list')
    tracker = DraftTracker()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError('Invalid capture record')
        if path.suffix == '.jsonl' and (record.get('source') != 'live_lcu' or record.get('schema_version') != 1):
            raise ValueError('Unsupported capture schema or missing provenance')
        status = record.get('status', 'ok')
        if status not in ('ok', 'disconnected', 'unavailable', 'error'):
            raise ValueError('Invalid capture connection status')
        flow = object_or_empty(record.get('gameflow'))
        phase = flow.get('phase', 'Unknown')
        raw = record.get('session')
        if status == 'ok' and phase == 'ChampSelect' and raw is not None:
            yield LcuSnapshot(status, phase, tracker.update(raw, flow), gameflow=flow, session=raw)
        else:
            tracker.reset()
            yield LcuSnapshot(status, phase, gameflow=flow)

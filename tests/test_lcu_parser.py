from copy import deepcopy
import json
from pathlib import Path

import pytest

from src.common.types import Role, TeamSide
from src.lcu.capture import CaptureWriter, replay
from src.lcu.connector import LcuSnapshot
from src.lcu.session_parser import DraftTracker, SessionParseError, parse_session

FIXTURES = Path(__file__).parent / 'fixtures' / 'lcu'


def scenario(name):
    return json.loads((FIXTURES / f'{name}.json').read_text())['frames']


def test_hover_click_lock_and_semantic_hash():
    states = [s.state for s in replay(FIXTURES / 'soloq_blue.json')]
    assert not states[0].is_in_champ_select
    assert states[1].my_side == TeamSide.BLUE
    assert states[1].local_role == Role.MIDDLE
    hover, clicked, locked = (s.my_team[0] for s in states[2:5])
    assert (hover.hover_champion_id, hover.champion_id, hover.is_locked) == (103, 0, False)
    assert (clicked.champion_id, clicked.is_locked) == (103, False)
    assert (locked.champion_id, locked.is_locked) == (103, True)
    assert states[3].my_bans == [64] and states[3].their_bans == [157]
    assert states[4].counter != states[5].counter
    assert states[4].last_update_hash == states[5].last_update_hash
    assert states[6].last_update_hash != states[5].last_update_hash
    assert [p.champion_id for p in states[6].pick_history] == [103, 238]
    assert states[6].history_complete


def test_red_side_and_hidden_enemy_roles():
    state = next(replay(FIXTURES / 'soloq_red.json')).state
    assert state.my_side == TeamSide.RED
    assert state.local_player_cell_id == 7 and state.local_role == Role.MIDDLE
    assert all(p.assigned_position is None for p in state.their_team)
    assert not state.history_complete


def test_custom_draft_missing_roles_and_nulls():
    state = next(replay(FIXTURES / 'custom_unknown.json')).state
    assert state.my_side is None and state.local_role is None
    assert state.my_bans == [] and state.actions == []
    assert state.trades == [] and state.pick_order_swaps == []
    assert all(p.spell1_id == 0 for p in state.my_team)


def test_pick_order_swap_and_finalization_trade_preserve_original_locks():
    states = [s.state for s in replay(FIXTURES / 'swaps.json')]
    assert states[1].pick_order_swaps[0].state == 'SENT'
    assert states[0].last_update_hash != states[1].last_update_hash
    assert states[2].my_team[0].pick_order == 1
    assert states[2].actions[0][0].actor_cell_id == 1
    assert [p.champion_id for p in states[-1].my_team[:2]] == [61, 103]
    assert all(p.is_locked for p in states[-1].my_team[:2])
    assert [(p.actor_cell_id, p.champion_id) for p in states[-1].pick_history] == [(1, 61), (0, 103)]
    assert states[-2].trades[0].state == 'RECEIVED'
    assert states[-1].last_update_hash != states[-2].last_update_hash
    assert states[-1].history_complete


def test_draft_exit_and_disconnect_reset_history():
    snapshots = list(replay(FIXTURES / 'reconnect.json'))
    assert snapshots[0].status == 'disconnected'
    assert snapshots[2].state.history_complete
    assert not snapshots[3].state.is_in_champ_select
    assert not snapshots[4].state.history_complete
    assert snapshots[5].state.pick_history == []
    assert snapshots[-1].state.game_id == 2
    assert [p.champion_id for p in snapshots[-1].state.pick_history] == [134]
    assert snapshots[-1].state.history_complete


@pytest.mark.parametrize('ally, expected', [(True, TeamSide.BLUE), (False, TeamSide.RED)])
def test_first_pick_fallback_is_only_for_known_sequential_ranked_draft(ally, expected):
    frame = scenario('custom_unknown')[0]
    raw, flow = frame['session'], frame['gameflow']
    raw['actions'] = [[{'id':1,'actorCellId':0,'championId':0,'type':'pick','isAllyAction':ally}]]
    flow['gameData']['queue']['id'] = 420
    assert parse_session(raw, flow).my_side == expected
    raw['hasSimultaneousPicks'] = True
    assert parse_session(raw, flow).my_side is None
    raw['hasSimultaneousPicks'] = False
    flow['gameData']['queue']['id'] = 0
    assert parse_session(raw, flow).my_side is None


def test_conflicting_team_sides_are_not_guessed():
    frame = scenario('soloq_blue')[1]
    frame['session']['myTeam'][0]['team'] = 2
    state = parse_session(frame['session'], frame['gameflow'])
    assert state.my_side is None
    assert 'conflicting_team_sides' in state.warnings


def test_future_action_is_not_a_clicked_selection():
    frame = scenario('soloq_blue')[2]
    frame['session']['actions'] = [[{'id':10,'actorCellId':0,'championId':103,'type':'pick','completed':False,'isInProgress':False}]]
    state = parse_session(frame['session'], frame['gameflow'])
    assert state.my_team[0].champion_id == 0
    assert state.my_team[0].hover_champion_id == 103
    assert not state.my_team[0].is_locked


def test_reordered_slots_and_timer_do_not_change_hash():
    frame = scenario('soloq_blue')[3]
    before = parse_session(frame['session'], frame['gameflow'])
    frame['session']['myTeam'].reverse()
    frame['session']['timer']['adjustedTimeLeftInPhase'] = 200
    frame['session']['counter'] = 500
    assert parse_session(frame['session'], frame['gameflow']).last_update_hash == before.last_update_hash


def test_invalid_payload_and_partial_records():
    with pytest.raises(SessionParseError):
        parse_session({})
    frame = scenario('soloq_blue')[3]
    raw = frame['session']
    raw['myTeam'].extend([None, {'cellId':0}])
    raw['actions'][0].extend([{'id':-1}, {'id':5,'type':'future-action'}])
    state = parse_session(raw, frame['gameflow'])
    assert len(state.my_team) == 5
    assert 'invalid_or_duplicate_cell' in state.warnings
    assert 'unsupported_or_duplicate_action' in state.warnings


def test_new_game_id_resets_without_an_idle_snapshot():
    frame = scenario('soloq_blue')[4]
    tracker = DraftTracker()
    assert tracker.update(frame['session'], frame['gameflow']).pick_history[0].champion_id == 103
    frame['session']['gameId'] = 2
    frame['session']['actions'][1][0]['championId'] = 134
    assert tracker.update(frame['session'], frame['gameflow']).pick_history[0].champion_id == 134


def test_capture_removes_identity_chat_unknown_fields_and_original_game_id(tmp_path):
    frame = scenario('soloq_blue')[4]
    raw, flow = frame['session'], frame['gameflow']
    raw['gameId'] = flow['gameData']['gameId'] = 9876543210
    raw['chatDetails'] = {'password':'PRIVATE_SECRET','multiUserChatId':'PRIVATE_CHAT'}
    raw['futureField'] = 'PRIVATE_FUTURE'
    raw['myTeam'][0].update(puuid='PRIVATE_UUID',summonerId=999123456,gameName='PRIVATE_NAME',tagLine='PRIVATE_TAG')
    flow['gameData']['teamOne'] = [{'summonerName':'PRIVATE_FLOW'}]
    path = tmp_path / 'capture.jsonl'
    writer = CaptureWriter(path)
    writer.write(LcuSnapshot('ok', 'ChampSelect', gameflow=flow, session=raw))
    writer.close()
    text = path.read_text()
    assert 'PRIVATE_' not in text and '9876543210' not in text and '999123456' not in text
    record = json.loads(text)
    assert record['source'] == 'live_lcu'
    assert record['session']['gameId'] == record['gameflow']['gameData']['gameId'] == 1
    state = next(replay(path)).state
    assert state.my_team[0].champion_id == 103 and state.my_team[0].is_locked
    with pytest.raises(FileExistsError):
        CaptureWriter(path)


def test_all_fixture_provenance_is_explicit():
    for path in FIXTURES.glob('*.json'):
        assert json.loads(path.read_text())['source'] == 'synthetic'
        assert list(replay(path))


@pytest.mark.parametrize('payload', [[], {'schema_version':1,'source':'synthetic','frames':None}])
def test_invalid_replay_wrapper_is_a_clear_error(tmp_path, payload):
    path = tmp_path / 'invalid.json'
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        list(replay(path))


def test_blind_pick_identity_and_order_survive_finalization_swap():
    frames = scenario('soloq_blue')
    tracker = DraftTracker()
    for frame in frames[1:]:
        before = tracker.update(frame['session'], frame['gameflow'])
    original = [p.model_dump() for p in before.pick_history]
    raw = deepcopy(frames[-1]['session'])
    raw['timer']['phase'] = 'FINALIZATION'
    raw['myTeam'][0]['championId'] = 61
    raw['myTeam'][1]['championId'] = 103
    raw['actions'][0][0]['championId'] = 61
    after = tracker.update(raw, frames[-1]['gameflow'])
    assert [p.model_dump() for p in after.pick_history] == original
    assert after.pick_history[0].champion_id == 103  # Ahri locked before enemy Zed.
    assert after.pick_history[0].order < after.pick_history[1].order
    assert after.pick_history[0].actor_cell_id == 0
    assert after.my_team[1].champion_id == 103  # Current owner is a different cell.

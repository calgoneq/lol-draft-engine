from copy import deepcopy
from io import StringIO

import numpy as np
import pytest
from rich.console import Console

from src.engine.personal_lane import PersonalLaneProfile, lane_observations
from src.lcu.connector import LcuSnapshot
from src.ml.personal_diagnostics import prior_lane_features, split_indices
from src.tui.dashboard import Dashboard
from tests.test_phase3_engine import NOW, draft, history_row, sim


def observation(mid='one', champion=498, role='BOTTOM', age=1, gold=142):
    game = history_row(cid=champion, role=role, age=age, mid=mid)
    game.update(queue_id=420, map_id=11, duration_s=1800, participant_id=4)
    timeline = dict(match_id=mid, puuid='mine', participant_id=4, opponent_participant_id=9,
                    timeline_status='available', gd_15=gold, snapshot_ms_15=900000, offset_ms_15=0)
    return game, timeline


def test_lane_profile_joins_identity_and_role_and_counts_valid_frames_only():
    pairs = [observation(), observation('two', gold=-42), observation('old', age=91),
             observation('future', age=-1), observation('middle', role='MIDDLE', gold=999),
             observation('jinx', champion=222, gold=-100), observation('missing', gold=None)]
    games, timelines = map(list, zip(*pairs))
    games.append(deepcopy(games[0]))
    timelines.append(deepcopy(timelines[0]))
    rows = lane_observations(games, timelines, as_of_ms=NOW)
    profile = PersonalLaneProfile(rows)
    assert profile.get(498, 'BOTTOM') == dict(personal_gd15=50., personal_gd15_n=2)
    assert profile.get(498, 'MIDDLE')['personal_gd15'] == 999
    assert profile.get(145, 'BOTTOM') == dict(personal_gd15=None, personal_gd15_n=0)
    assert PersonalLaneProfile().get(498, 'BOTTOM')['personal_gd15'] is None


@pytest.mark.parametrize('change', [
    {'puuid': 'other'}, {'participant_id': 9}, {'opponent_participant_id': None},
    {'gd_15': float('nan')}, {'gd_15': float('inf')}, {'gd_15': True},
    {'snapshot_ms_15': 906000, 'offset_ms_15': 6000}, {'offset_ms_15': 1},
    {'timeline_status': 'missing'},
])
def test_invalid_lane_measurements_are_unknown(change):
    game, timeline = observation()
    timeline.update(change)
    assert lane_observations([game], [timeline], as_of_ms=NOW) == []


def test_conflicting_duplicates_unfinished_games_and_short_games_are_excluded():
    game, timeline = observation()
    conflicting = dict(timeline, gd_15=10000)
    assert lane_observations([game], [timeline, conflicting], as_of_ms=NOW) == []
    for change in ({'game_end_ms': NOW}, {'role_reliable': False}, {'duration_s': 899}, {'queue_id': 400}):
        assert lane_observations([dict(game, **change)], [timeline], as_of_ms=NOW) == []
    timeline.update(snapshot_ms_15=905000, offset_ms_15=5000)
    assert len(lane_observations([game], [timeline], as_of_ms=NOW)) == 1


def test_lane_stats_change_display_without_changing_probability_utility_or_attribution():
    simulator = sim()
    state = draft()
    state.my_team[3].champion_id = 498
    state.my_team[3].is_locked = True
    before = simulator.analyze(state)
    simulator.personal_lane = PersonalLaneProfile([dict(champion_id=498, role='BOTTOM', gd_15=142)])
    after = simulator.analyze(state)
    for field in ('p_win', 'logit', 'expected_gd15', 'recommendation_utility'):
        assert after[field] == before[field]
    assert after['personal_gd15'] == 142 and after['personal_gd15_n'] == 1
    np.testing.assert_array_equal(after['attribution']['values'], before['attribution']['values'])
    for old, new in zip(before['recommendations'], after['recommendations']):
        for a, b in zip(old['top_picks'], new['top_picks']):
            assert a['champion_id'] == b['champion_id']
            assert a['p_win'] == b['p_win'] and a['recommendation_utility'] == b['recommendation_utility']
            if new['team'] == 1:
                assert 'personal_gd15' not in b
    dashboard = Dashboard(simulator, {'498': 'Xayah'})
    dashboard.consume(LcuSnapshot('ok', 'ChampSelect', state))
    output = StringIO()
    Console(file=output, width=160, height=50).print(dashboard.render(160, 50))
    assert 'Ty +142g (n=1)' in output.getvalue()
    assert 'Moje GD15' in output.getvalue() and 'Meta GD15' in output.getvalue()
    assert '90 dni' in output.getvalue()


def test_diagnostic_profiles_use_only_finished_prior_games():
    rows = [dict(observation(str(i), age=10-i)[0], gd_15=i*100) for i in range(10)]
    original = prior_lane_features(rows)
    assert original[0].tolist() == [0, .5, 0]
    changed = deepcopy(rows)
    for row in changed[6:]:
        row['gd_15'] = 100000
    np.testing.assert_array_equal(prior_lane_features(changed)[:7], original[:7])
    changed[0]['game_end_ms'] = rows[3]['game_start_ms']
    assert prior_lane_features(changed)[3, 2] == 2
    train, test, boundary = split_indices(rows)
    assert max(rows[i]['game_end_ms'] for i in train) < boundary
    assert min(rows[i]['game_start_ms'] for i in test) >= boundary
    assert not set(train) & set(test)


def test_loader_reads_both_private_files_and_keeps_missing_timeline_unknown(tmp_path):
    import polars as pl
    from src.common.config import AppConfig
    from src.engine.loaders import load_engine
    from src.etl.build_matrices import build_matrices
    from tests.test_phase2_etl import dataset

    dataset(tmp_path)
    artifact = tmp_path / 'artifacts'
    build_matrices(tmp_path / 'games.parquet', artifact, patch='16.22')
    private = tmp_path / 'raw' / 'private'
    private.mkdir(parents=True)
    game, timeline = observation()
    pl.DataFrame([game]).write_parquet(private / 'my_games.parquet')
    timeline_path = private / 'my_timeline_features.parquet'
    pl.DataFrame([timeline]).write_parquet(timeline_path)

    def load(**kwargs):
        return load_engine(artifact, AppConfig(), raw_root=private.parent, as_of_ms=NOW,
                           enable_phase5=False, **kwargs)

    model = load()
    assert model.personal.summary['games_used'] == 1
    assert model.personal_lane.get(498, 'BOTTOM') == dict(personal_gd15=142, personal_gd15_n=1)
    timeline_path.unlink()
    model = load()
    assert model.personal.summary['games_used'] == 1
    assert model.personal_lane.get(498, 'BOTTOM')['personal_gd15'] is None
    # Global evaluations must never read either private file.
    timeline_path.write_bytes(b'not parquet')
    (private / 'my_games.parquet').write_bytes(b'not parquet')
    model = load(include_personal=False)
    assert model.personal.summary['games_used'] == 0
    assert model.personal_lane.get(498, 'BOTTOM')['personal_gd15_n'] == 0

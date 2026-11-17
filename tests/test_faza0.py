from copy import deepcopy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.common.types import Role, DraftState, PlayerSlot, TeamSide
from src.common.config import load_config
from src.common.metadata import load_champion_traits, load_player_pool, PlayerPool
from src.collector import ddragon, patch_diff

FIXTURES = Path(__file__).parent / 'fixtures' / 'ddragon'


@pytest.fixture
def snapshots():
    return tuple(json.loads((FIXTURES / f'{v}.json').read_text()) for v in ('16.22.1', '16.21.1'))


@pytest.mark.parametrize('raw, expected', [
    ('top', Role.TOP), ('jungle', Role.JUNGLE), ('middle', Role.MIDDLE),
    ('mid', Role.MIDDLE), ('bottom', Role.BOTTOM), ('utility', Role.UTILITY),
    ('support', Role.UTILITY), (' ADC ', Role.BOTTOM), ('', None),
    (None, None), ('   ', None), ('UNKNOWN_ROLE', None),
])
def test_role_enum_canonical(raw, expected):
    assert Role.from_lcu(raw) == expected
    assert [r.value for r in Role] == ['TOP', 'JUNGLE', 'MIDDLE', 'BOTTOM', 'UTILITY']


def test_draft_state_independent_lists_and_roles():
    state, other = DraftState(), DraftState()
    state.my_team.append(PlayerSlot(cell_id=0, champion_id=103, assigned_position=Role.MIDDLE))
    assert state.my_side is None
    assert state.my_team[0].assigned_position == Role.MIDDLE
    assert other.my_team == []


def test_repository_configuration():
    cfg = load_config()
    assert cfg.league.platform == 'eun1'
    assert cfg.engine.dodge_warning_wr_threshold == 0.38
    assert cfg.engine.pair_shrinkage_constant == 200.0
    assert cfg.riot_api_key is None
    assert load_player_pool().pool[0].champion_id == 498
    traits = load_champion_traits()
    assert traits.for_champion('Ahri').range_type == 'RANGED'
    assert traits.for_champion('Unknown').range_type is None


@pytest.mark.parametrize('section, field, value', [
    ('engine', 'dodge_warning_wr_threshold', '2.0'),
    ('engine', 'dodge_warning_wr_threshold', '-0.1'),
    ('engine', 'personal_history_half_life_days', '0.0'),
    ('engine', 'pair_shrinkage_constant', '0.0'),
    ('engine', 'lambda_risk', '-1.0'),
    ('engine', 'lambda_risk', 'nan'),
    ('engine', 'lambda_risk', 'inf'),
    ('lcu', 'poll_interval_ms', '-10'),
    ('lcu', 'request_timeout_s', '0.0'),
    ('collector', 'timeline_subsample_size', '0'),
    ('collector', 'queue_id', '-1'),
    ('league', 'routing', '"typo"'),
    ('engine', 'misspelled_setting', '1'),
])
def test_reject_invalid_settings(tmp_path, section, field, value):
    path = tmp_path / 'settings.toml'
    path.write_text(f'[{section}]\n{field} = {value}\n')
    with pytest.raises(ValidationError):
        load_config(path)


def test_settings_paths_and_override_precedence(tmp_path, monkeypatch):
    settings, dotenv = tmp_path / 'settings.toml', tmp_path / '.env'
    settings.write_text('[league]\nplatform = "euw1"\n')
    dotenv.write_text('RIOT_PLATFORM=eun1\nRIOT_API_KEY=test-secret\nLOL_PATH=/tmp/league\n')
    cfg = load_config(settings, env_path=dotenv)
    assert cfg.league.platform == 'eun1'
    assert cfg.league.client_path == Path('/tmp/league')
    assert cfg.riot_api_key.get_secret_value() == 'test-secret'
    assert 'test-secret' not in repr(cfg)
    monkeypatch.setenv('RIOT_PLATFORM', 'na1')
    monkeypatch.setenv('RIOT_ROUTING', 'americas')
    monkeypatch.setenv('RIOT_API_KEY', '')
    monkeypatch.chdir(tmp_path.parent)
    cfg = load_config(settings, env_path=dotenv)
    assert cfg.league.platform == 'na1'
    assert cfg.league.routing == 'americas'
    assert cfg.riot_api_key is None
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / 'missing.toml')


def test_pool_rejects_duplicate_role_and_invalid_weights():
    pool = load_player_pool().model_dump()
    pool['pool'].append(pool['pool'][0])
    with pytest.raises(ValidationError, match='Duplicate'):
        PlayerPool.model_validate(pool)
    pool['pool'] = [dict(pool['pool'][0], comfort_weight=2)]
    with pytest.raises(ValidationError):
        PlayerPool.model_validate(pool)


def test_champion_map_roundtrip_and_cache(tmp_path, monkeypatch, snapshots):
    current, _ = snapshots
    monkeypatch.setattr(ddragon, 'fetch_champion_data', lambda **kwargs: current)
    path = tmp_path / 'champion_map.json'
    data = ddragon.build_champion_map(version='16.22.1', save_path=path)
    assert data['id_to_name'][103] == 'Ahri'
    assert data['name_to_id']['aurelion sol'] == 136
    assert data['key_to_id']['aurelionsol'] == 136
    monkeypatch.setattr(ddragon, 'fetch_champion_data', lambda **kwargs: pytest.fail('Cache must not fetch'))
    assert ddragon.load_champion_map(path) == data


@pytest.mark.parametrize('versions, current, expected', [
    (['16.22.2', '16.22.1', '16.21.1'], None, ('16.22.2', '16.21.1')),
    (['16.22.1', '16.21.1', '16.20.1'], '16.21.1', ('16.21.1', '16.20.1')),
    (['16.9.1', '16.10.2', '16.10.10', '16.11.1'], None, ('16.11.1', '16.10.10')),
    (['15.24.1', '16.1.1'], None, ('16.1.1', '15.24.1')),
    (['lolpatch_7.20', '16.22.1', '16.21.1'], None, ('16.22.1', '16.21.1')),
])
def test_previous_distinct_patch(versions, current, expected):
    assert patch_diff.resolve_patch_versions(current, versions=versions) == expected


@pytest.mark.parametrize('current, previous', [
    ('16.22.2', '16.22.1'), ('16.21.1', '16.22.1'), ('bad', '16.21.1'),
])
def test_reject_invalid_patch_pairs(current, previous):
    with pytest.raises(ValueError):
        patch_diff.resolve_patch_versions(current, previous)


def test_explicit_pair_never_fetches_versions(monkeypatch):
    monkeypatch.setattr(patch_diff, 'fetch_versions', lambda: pytest.fail('Unnecessary request'))
    assert patch_diff.resolve_patch_versions('16.22.1', '16.21.1') == ('16.22.1', '16.21.1')
    with pytest.raises(ValueError, match='previous distinct'):
        patch_diff.resolve_patch_versions('16.22.1', versions=['16.22.2', '16.22.1'])
    with pytest.raises(ValueError, match='No Data Dragon'):
        patch_diff.resolve_patch_versions(versions=[])


def test_recorded_ability_only_change(snapshots):
    current, previous = snapshots
    assert current['data']['Kayle']['stats'] == previous['data']['Kayle']['stats']
    gamma, reasons = patch_diff.compare_champion_data(current, previous)
    assert gamma[10] == 0.25  # Kayle's cooldown changes must not be classified unchanged.
    assert 'abilities' in reasons[10]
    assert gamma[103] == 0.9
    assert 103 not in reasons


@pytest.mark.parametrize('change, expected_reason', [
    ('stats', 'base_stats'), ('spell', 'abilities'), ('passive', 'passive'),
    ('new', 'new_champion'),
])
def test_changes_with_fixed_inputs(snapshots, change, expected_reason):
    _, previous = snapshots
    current = deepcopy(previous)
    ahri = current['data']['Ahri']
    if change == 'stats':
        ahri['stats']['hp'] += 10
    elif change == 'spell':
        ahri['spells'][0]['cooldown'] = [1, 1, 1, 1, 1]
    elif change == 'passive':
        ahri['passive']['description'] = 'Different gameplay mechanic'
    else:
        del previous['data']['Ahri']
    gamma, reasons = patch_diff.compare_champion_data(current, previous)
    assert gamma[103] == (0.0 if change == 'new' else 0.25)
    assert expected_reason in reasons[103]


def test_cosmetics_and_internal_rename_do_not_discount(snapshots):
    _, previous = snapshots
    current = deepcopy(previous)
    current['data']['Ahri']['spells'][0]['image']['sprite'] = 'new-sprite.png'
    current['data']['Ahri']['passive']['image']['full'] = 'new.png'
    current['data']['NewAhriKey'] = current['data'].pop('Ahri')
    gamma, _ = patch_diff.compare_champion_data(current, previous)
    assert gamma[103] == 0.9


@pytest.mark.parametrize('unchanged, changed', [(2, .25), (.9, -.1), (.9, .9), (.9, float('nan'))])
def test_invalid_gamma_arguments(snapshots, unchanged, changed):
    with pytest.raises(ValueError):
        patch_diff.compare_champion_data(*snapshots, default_untouched_gamma=unchanged, changed_gamma=changed)


def test_report_uses_notes_when_ddragon_omits_change(snapshots, monkeypatch, tmp_path):
    current, previous = snapshots
    monkeypatch.setattr(patch_diff, 'fetch_champion_data', lambda v, **kw: current if v == '16.22.1' else previous)
    notes = json.loads((patch_diff.CONFIG_DIR / 'patch_overrides.json').read_text())
    ids = {c['key'] for c in current['data'].values()}
    notes['reviews'][0]['champions'] = {k: v for k, v in notes['reviews'][0]['champions'].items() if k in ids}
    path = tmp_path / 'overrides.json'
    path.write_text(json.dumps(notes))
    report = patch_diff.build_patch_report('16.22.1', '16.21.1', overrides_path=path)
    assert report.coverage == 'reviewed_direct_champion_changes'
    assert report.gamma_by_champion[136] == .25  # Aurelion Sol's scaling isn't represented in DDragon.
    assert report.gamma_by_champion[42] == .25  # Corki likewise requires patch-note evidence.
    assert report.gamma_by_champion[800] == .15
    assert report.gamma_by_champion[103] == .9
    assert any(reason.startswith('patch_notes:') for reason in report.changes[42])
    assert patch_diff.compute_patch_diff('16.22.1', '16.21.1', overrides_path=path) == report.gamma_by_champion


def test_unreviewed_patch_is_explicit(snapshots, monkeypatch, tmp_path):
    current, previous = snapshots
    monkeypatch.setattr(patch_diff, 'fetch_champion_data', lambda v, **kw: current if v == '16.22.2' else previous)
    with pytest.warns(UserWarning, match='No patch-note review'):
        report = patch_diff.build_patch_report('16.22.2', '16.21.1')
    assert report.coverage == 'data_dragon_only'
    assert len(report.sources) == 2


def test_empty_or_incomplete_data_is_rejected(snapshots):
    _, previous = snapshots
    with pytest.raises(ValueError, match='empty'):
        patch_diff.compare_champion_data({'data': {}}, previous)
    current = deepcopy(previous)
    del current['data']['Ahri']['spells']
    with pytest.raises(ValueError, match='Full champion data'):
        patch_diff.compare_champion_data(current, previous)

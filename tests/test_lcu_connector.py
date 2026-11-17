import base64
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import psutil
import pytest

import main
from src.common.config import AppConfig, LeagueSettings
from src.lcu import connector as module
from src.lcu.connector import CHAMP_SELECT_PATH, GAMEFLOW_PATH, LcuConnector, LcuCredentials, discover_credentials, parse_lockfile

FIXTURES = Path(__file__).parent / 'fixtures' / 'lcu'


def frame():
    return json.loads((FIXTURES / 'soloq_blue.json').read_text())['frames'][4]


def credentials():
    return LcuCredentials(123, 54321, 'test-token')


def response_for(request):
    data = frame()
    return httpx.Response(200, json=data['gameflow'] if request.url.path == GAMEFLOW_PATH else data['session'])


def test_lockfile_validation_and_redaction():
    c = parse_lockfile('LeagueClient:123:54321:test-token:https\n')
    assert c.port == 54321 and c.password == 'test-token'
    assert 'test-token' not in repr(c)
    for invalid in ['partial', 'LeagueClient:123:54321:test-token:http', 'LeagueClient:0:9000:secret:https',
                    'LeagueClient:123:99999:secret:https', 'LeagueClient:bad:9000:secret:https']:
        with pytest.raises(ValueError) as error:
            parse_lockfile(invalid)
        assert 'secret' not in str(error.value) and 'test-token' not in str(error.value)


def test_explicit_lockfile_and_partial_startup(tmp_path, monkeypatch):
    monkeypatch.setattr(module.psutil, 'process_iter', lambda *args: [])
    lockfile = tmp_path / 'lockfile'
    league = LeagueSettings(client_path=tmp_path, macos_path=str(tmp_path), windows_path=str(tmp_path))
    lockfile.write_text('LeagueClient:123:54321:test-token:https')
    assert discover_credentials(league) == credentials()
    lockfile.write_text('LeagueClient:123:')
    assert discover_credentials(league) is None
    lockfile.unlink()
    assert discover_credentials(league) is None


@pytest.mark.parametrize('args', [
    ['LeagueClientUx.exe', '--app-port=54321', '--remoting-auth-token=test-token'],
    ['LeagueClientUx.exe', '--app-port', '54321', '--remoting-auth-token', 'test-token'],
])
def test_windows_process_credentials(args, tmp_path, monkeypatch):
    process = SimpleNamespace(info={'pid':123,'name':'LeagueClientUx.exe'},cmdline=lambda:args)
    monkeypatch.setattr(module.psutil, 'process_iter', lambda *args: [process])
    assert discover_credentials(LeagueSettings(macos_path=str(tmp_path))) == credentials()


def test_access_denied_process_does_not_block_default_lockfile(tmp_path, monkeypatch):
    def denied():
        raise psutil.AccessDenied(99)
    process = SimpleNamespace(info={'pid':99,'name':'LeagueClientUx'},cmdline=denied,cwd=denied)
    monkeypatch.setattr(module.psutil, 'process_iter', lambda *args: [process])
    (tmp_path / 'lockfile').write_text('LeagueClient:123:54321:test-token:https')
    assert discover_credentials(LeagueSettings(macos_path=str(tmp_path),windows_path=str(tmp_path))) == credentials()


def test_unrelated_processes_are_not_inspected(tmp_path, monkeypatch):
    def fail():
        pytest.fail('Must not inspect the game or unrelated processes')
    process = SimpleNamespace(info={'pid':1,'name':'League of Legends.exe'},cmdline=fail)
    monkeypatch.setattr(module.psutil, 'process_iter', lambda *args: [process])
    assert discover_credentials(LeagueSettings(macos_path=str(tmp_path),windows_path=str(tmp_path))) is None


async def test_poll_is_get_only_loopback_and_authenticated(monkeypatch):
    calls = []
    def handler(request):
        calls.append(request)
        return response_for(request)
    # A process-wide proxy must never receive local LCU credentials.
    monkeypatch.setenv('HTTPS_PROXY', 'http://unreachable.invalid:8000')
    async with LcuConnector(AppConfig(), discover=credentials, transport=httpx.MockTransport(handler)) as client:
        snapshot = await client.poll()
        assert snapshot.status == 'ok' and snapshot.state.my_team[0].is_locked
        assert client._client.trust_env is False
        with pytest.raises(ValueError, match='allowlisted'):
            await client._get('https://example.com/')
    assert [r.url.path for r in calls] == [GAMEFLOW_PATH, CHAMP_SELECT_PATH]
    expected = 'Basic ' + base64.b64encode(b'riot:test-token').decode()
    assert all(r.method == 'GET' and r.url.scheme == 'https' and r.url.host == '127.0.0.1' and r.url.port == 54321 for r in calls)
    assert all(r.headers['Authorization'] == expected for r in calls)


async def test_idle_phase_never_requests_champ_select():
    calls = []
    def handler(request):
        calls.append(request.url.path)
        return httpx.Response(200,json={'phase':'Lobby'})
    async with LcuConnector(AppConfig(),discover=credentials,transport=httpx.MockTransport(handler)) as client:
        snapshot = await client.poll()
    assert snapshot.status == 'ok' and not snapshot.state.is_in_champ_select
    assert calls == [GAMEFLOW_PATH]


@pytest.mark.parametrize('status', [401,403,404,429,500,503,302])
async def test_transient_http_errors_clear_state_and_do_not_follow_redirects(status):
    calls = []
    def handler(request):
        calls.append(request.url.host)
        return httpx.Response(status,headers={'Location':'https://example.com/', 'Retry-After':'3'})
    async with LcuConnector(AppConfig(),discover=credentials,transport=httpx.MockTransport(handler)) as client:
        snapshot = await client.poll()
    assert snapshot.status == 'unavailable' and snapshot.detail == f'http_{status}'
    assert not snapshot.state.is_in_champ_select
    assert calls == ['127.0.0.1']
    if status == 429:
        assert snapshot.retry_after_s == 3


@pytest.mark.parametrize('error_type', [httpx.ConnectError, httpx.ReadTimeout])
async def test_connection_error_can_recover(error_type):
    failing = True
    def handler(request):
        if failing:
            raise error_type('Do not log test-token',request=request)
        return response_for(request)
    async with LcuConnector(AppConfig(),discover=credentials,transport=httpx.MockTransport(handler)) as client:
        first = await client.poll()
        assert first.detail == 'connection_failed'
        assert 'test-token' not in repr(first)
        failing = False
        assert (await client.poll()).status == 'ok'


async def test_restart_rotates_port_and_authentication():
    current = credentials()
    calls = []
    def handler(request):
        calls.append((request.url.port,request.headers['Authorization']))
        return response_for(request)
    async with LcuConnector(AppConfig(),discover=lambda:current,transport=httpx.MockTransport(handler)) as client:
        await client.poll()
        old = client._client
        current = LcuCredentials(456,54322,'rotated-token')
        state = await client.poll()
        assert old.is_closed
        assert state.status == 'ok'
        assert not state.state.history_complete  # Reattached after lock, not fabricated history.
    assert calls[0][0] == 54321 and calls[2][0] == 54322
    assert calls[0][1] != calls[2][1]


async def test_disappearance_clears_previous_draft():
    current = credentials()
    async with LcuConnector(AppConfig(),discover=lambda:current,transport=httpx.MockTransport(response_for)) as client:
        assert (await client.poll()).state.is_in_champ_select
        current = None
        snapshot = await client.poll()
        assert snapshot.status == 'disconnected'
        assert snapshot.state.pick_history == []
        assert client._client is None


@pytest.mark.parametrize('payload, expected', [(None,'invalid_payload'), ('not json','invalid_json'), ({},'missing_gameflow_phase')])
async def test_malformed_gameflow_is_retryable(payload, expected):
    def handler(request):
        if payload is None:
            return httpx.Response(200,content='null')
        return httpx.Response(200,content='not json') if payload == 'not json' else httpx.Response(200,json=payload)
    async with LcuConnector(AppConfig(),discover=credentials,transport=httpx.MockTransport(handler)) as client:
        snapshot = await client.poll()
    assert snapshot.status == 'unavailable' and snapshot.detail == expected


async def test_malformed_session_does_not_crash_polling():
    def handler(request):
        return httpx.Response(200,json={'phase':'ChampSelect'} if request.url.path == GAMEFLOW_PATH else {})
    async with LcuConnector(AppConfig(),discover=credentials,transport=httpx.MockTransport(handler)) as client:
        snapshot = await client.poll()
    assert snapshot.status == 'error' and not snapshot.state.is_in_champ_select


async def test_champ_select_404_clears_old_state_then_recovers():
    missing = False
    def handler(request):
        if missing and request.url.path == CHAMP_SELECT_PATH:
            return httpx.Response(404)
        return response_for(request)
    async with LcuConnector(AppConfig(),discover=credentials,transport=httpx.MockTransport(handler)) as client:
        assert (await client.poll()).state.is_in_champ_select
        missing = True
        snapshot = await client.poll()
        assert snapshot.status == 'unavailable'
        assert snapshot.state.pick_history == []
        missing = False
        assert (await client.poll()).state.is_in_champ_select


async def test_retry_after_is_not_shortened():
    transport = httpx.MockTransport(lambda request: httpx.Response(429,headers={'Retry-After':'120'}))
    async with LcuConnector(AppConfig(),discover=credentials,transport=transport) as client:
        assert (await client.poll()).retry_after_s == 120


async def test_watch_suppresses_duplicate_snapshots_and_cleans_up(monkeypatch):
    from src.lcu.connector import LcuSnapshot
    snapshots = iter([LcuSnapshot('ok','Lobby'),LcuSnapshot('ok','Lobby'),LcuSnapshot('ok','ReadyCheck')])
    client = LcuConnector(AppConfig(),discover=lambda:None)
    async def poll(): return next(snapshots)
    async def no_sleep(seconds): pass
    monkeypatch.setattr(client,'poll',poll)
    monkeypatch.setattr(module.asyncio,'sleep',no_sleep)
    stream = client.watch()
    assert (await anext(stream)).gameflow_phase == 'Lobby'
    assert (await anext(stream)).gameflow_phase == 'ReadyCheck'
    await stream.aclose()
    assert client._client is None


def test_cli_replay_and_disconnected_check(monkeypatch,capsys):
    assert main.main(['replay',str(FIXTURES/'swaps.json')]) == 0
    assert 'observed locks: 2' in capsys.readouterr().out
    monkeypatch.setattr(module,'discover_credentials',lambda cfg:None)
    assert main.main(['lcu','--once']) == 0
    assert 'client_not_found' in capsys.readouterr().out

@pytest.mark.parametrize('exception', [psutil.AccessDenied(7), psutil.NoSuchProcess(7), PermissionError('starting')])
def test_windows_process_race_continues_to_next_process(exception, tmp_path, monkeypatch):
    def unavailable():
        raise exception
    dead = SimpleNamespace(info={'pid':7,'name':'LeagueClientUx.exe'}, cmdline=unavailable, cwd=unavailable)
    good = SimpleNamespace(info={'pid':123,'name':'LeagueClientUx.exe'}, cmdline=lambda:['--app-port=54321','--remoting-auth-token=test-token'])
    monkeypatch.setattr(module.psutil, 'process_iter', lambda *args: [dead,good])
    assert discover_credentials(LeagueSettings(client_path=tmp_path)) == credentials()


def test_lockfile_permission_error_is_transient(tmp_path, monkeypatch):
    original = Path.read_text
    def denied(path, *args, **kwargs):
        if path.name == 'lockfile':
            raise PermissionError('locked by client startup')
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'read_text', denied)
    monkeypatch.setattr(module.psutil, 'process_iter', lambda *args: [])
    assert discover_credentials(LeagueSettings(client_path=tmp_path)) is None

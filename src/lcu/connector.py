"""Read-only LCU polling, bounded to HTTPS on literal 127.0.0.1."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import math
from pathlib import Path
import ssl
import sys
from typing import Any, Callable, Literal

import httpx
import psutil

from src.common.config import AppConfig, LeagueSettings, LcuSettings
from src.common.types import DraftState
from src.lcu.session_parser import DraftTracker, SessionParseError, integer, object_or_empty

GAMEFLOW_PATH = '/lol-gameflow/v1/session'
CHAMP_SELECT_PATH = '/lol-champ-select/v1/session'
_PROCESS_NAMES = {'leagueclientux', 'leagueclientux.exe', 'leagueclient', 'leagueclient.exe'}


@dataclass(frozen=True)
class LcuCredentials:
    pid: int
    port: int
    password: str = field(repr=False)

    def __post_init__(self) -> None:
        if self.pid <= 0 or not 1 <= self.port <= 65535 or not self.password:
            raise ValueError('Invalid LCU credentials')


def parse_lockfile(contents: str) -> LcuCredentials:
    """Parse name:pid:port:password:https without exposing contents in errors."""
    parts = contents.strip().split(':')
    if len(parts) != 5 or parts[4].lower() != 'https':
        raise ValueError('Invalid LCU lockfile format or protocol')
    try:
        return LcuCredentials(pid=int(parts[1]), port=int(parts[2]), password=parts[3])
    except ValueError:
        raise ValueError('Invalid LCU lockfile credentials') from None


def _read_lockfile(path: Path, diagnostics=None, source='lockfile') -> LcuCredentials | None:
    try:
        credentials = parse_lockfile(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        status = 'missing'
    except PermissionError:
        status = 'permission_denied'
    except (UnicodeError, ValueError):
        status = 'invalid'
    except OSError:
        status = 'unreadable'
    else:
        if diagnostics is not None:diagnostics.append(dict(source=source,status='ok'))
        return credentials
    if diagnostics is not None:diagnostics.append(dict(source=source,status=status))
    return None


def _argument(args: list[str], name: str) -> str | None:
    for i, arg in enumerate(args):
        if arg.startswith(name + '='):
            return arg.split('=', 1)[1]
        if arg == name and i + 1 < len(args):
            return args[i + 1]
    return None


def _lock_path(path: Path) -> Path:
    return path if path.name == 'lockfile' else path / 'lockfile'


def discover_credentials(league: LeagueSettings, *, diagnostics=None) -> LcuCredentials | None:
    """Explicit path, League client processes, then OS-specific installation path.

    Process command lines are only read for LeagueClient/LeagueClientUx, never
    logged; no access to the game process or process memory is involved.
    """
    if league.client_path:
        credentials = _read_lockfile(_lock_path(league.client_path), diagnostics, 'configured_lockfile')
        if credentials:
            return credentials
    try:
        for process in psutil.process_iter(['pid', 'name']):
            if (process.info.get('name') or '').lower() not in _PROCESS_NAMES:
                continue
            try:
                args = process.cmdline()
            except (psutil.Error, OSError):
                if diagnostics is not None:diagnostics.append(dict(source='process_arguments',status='unavailable'))
                args = []
            port, password = _argument(args, '--app-port'), _argument(args, '--remoting-auth-token')
            if port and password:
                try:
                    found = LcuCredentials(process.info['pid'], int(port), password)
                    if diagnostics is not None:diagnostics.append(dict(source='process_arguments',status='ok'))
                    return found
                except ValueError:
                    pass
            install = _argument(args, '--install-directory')
            if install:
                credentials = _read_lockfile(Path(install) / 'lockfile', diagnostics, 'process_lockfile')
                if credentials:
                    return credentials
            try:
                credentials = _read_lockfile(Path(process.cwd()) / 'lockfile', diagnostics, 'process_lockfile')
                if credentials:
                    return credentials
            except (psutil.Error, OSError):
                continue
    except (psutil.Error, OSError):
        if diagnostics is not None:diagnostics.append(dict(source='process_scan',status='unavailable'))
    fallback = league.windows_path if sys.platform == 'win32' else league.macos_path
    return _read_lockfile(Path(fallback) / 'lockfile', diagnostics, 'default_lockfile')


@dataclass
class LcuSnapshot:
    status: Literal['ok', 'disconnected', 'unavailable', 'error']
    gameflow_phase: str = 'Unknown'
    state: DraftState = field(default_factory=DraftState)
    detail: str | None = None
    retry_after_s: float = 0.0
    # Kept in memory only for allowlisted, anonymized capture; never auto-serialized.
    gameflow: dict[str, Any] | None = field(default=None, repr=False)
    session: dict[str, Any] | None = field(default=None, repr=False)

    @property
    def change_key(self) -> tuple:
        data=object_or_empty(object_or_empty(self.gameflow).get('gameData'))
        queue=object_or_empty(data.get('queue'))
        return (self.status,self.gameflow_phase,self.state.last_update_hash,self.detail,
                integer(data.get('gameId')),integer(queue.get('id'),-1))


class _EndpointUnavailable(Exception):
    def __init__(self, detail: str, retry_after_s: float = 0):
        self.detail = detail
        self.retry_after_s = retry_after_s


class LcuConnector:
    def __init__(
        self, config: AppConfig, *,
        discover: Callable[[], LcuCredentials | None] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings: LcuSettings = config.lcu
        self._discover = discover if discover is not None else lambda: discover_credentials(config.league)
        self._transport = transport
        self._credentials: LcuCredentials | None = None
        self._client: httpx.AsyncClient | None = None
        self._tracker = DraftTracker()

    async def __aenter__(self) -> 'LcuConnector':
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._client:
            await self._client.aclose()
        self._client = None
        self._credentials = None
        self._tracker.reset()

    async def _connect(self, credentials: LcuCredentials) -> None:
        if credentials == self._credentials and self._client is not None:
            return
        await self.aclose()
        verify = ssl.create_default_context(cafile=self.settings.ca_bundle) if self.settings.ca_bundle else False
        self._client = httpx.AsyncClient(
            base_url=f'https://127.0.0.1:{credentials.port}',
            auth=httpx.BasicAuth('riot', credentials.password),
            verify=verify, trust_env=False, follow_redirects=False,
            timeout=self.settings.request_timeout_s, transport=self._transport,
        )
        self._credentials = credentials

    async def _get(self, path: str) -> dict[str, Any]:
        if path not in (GAMEFLOW_PATH, CHAMP_SELECT_PATH):
            raise ValueError('LCU endpoint is not allowlisted')
        assert self._client is not None
        response = await self._client.get(path)
        if response.status_code != 200:
            delay = 0.0
            if response.status_code == 429:
                try:
                    value = float(response.headers.get('Retry-After', '0'))
                    delay = max(0.0, value) if math.isfinite(value) else 0.0
                except ValueError:
                    pass
            raise _EndpointUnavailable(f'http_{response.status_code}', delay)
        try:
            data = response.json()
        except ValueError:
            raise _EndpointUnavailable('invalid_json') from None
        if not isinstance(data, dict):
            raise _EndpointUnavailable('invalid_payload')
        return data

    async def poll(self) -> LcuSnapshot:
        try:
            credentials = self._discover()
        except (OSError, ValueError, psutil.Error):
            credentials = None
        if credentials is None:
            await self.aclose()
            return LcuSnapshot('disconnected', detail='client_not_found')
        gameflow, session, phase = None, None, 'Unknown'
        try:
            await self._connect(credentials)
            gameflow = await self._get(GAMEFLOW_PATH)
            phase = gameflow.get('phase')
            if not isinstance(phase, str) or not phase:
                phase = 'Unknown'
                raise _EndpointUnavailable('missing_gameflow_phase')
            if phase != 'ChampSelect':
                self._tracker.reset()
                return LcuSnapshot('ok', phase, gameflow=gameflow)
            session = await self._get(CHAMP_SELECT_PATH)
            state = self._tracker.update(session, gameflow)
            return LcuSnapshot('ok', phase, state, gameflow=gameflow, session=session)
        except _EndpointUnavailable as exc:
            self._tracker.reset()
            if exc.detail in ('http_401', 'http_403'):
                await self.aclose()
            return LcuSnapshot('unavailable', phase, detail=exc.detail, retry_after_s=exc.retry_after_s, gameflow=gameflow)
        except (httpx.HTTPError, OSError) as exc:
            causes, seen = [exc], set()
            tls_failed = False
            while causes:
                cause = causes.pop()
                if cause is None or id(cause) in seen:continue
                seen.add(id(cause))
                tls_failed |= isinstance(cause, ssl.SSLError)
                causes.extend((cause.__cause__, cause.__context__))
            await self.aclose()
            # Do not print request objects/headers, credentials, or response bodies.
            return LcuSnapshot('unavailable', phase, detail='tls_failed' if tls_failed else 'connection_failed')
        except SessionParseError:
            self._tracker.reset()
            return LcuSnapshot('error', phase, detail='invalid_champ_select_payload', gameflow=gameflow)

    async def watch(self):
        """Emit state changes only. Cancellation/KeyboardInterrupt closes the client."""
        previous = None
        try:
            while True:
                snapshot = await self.poll()
                if snapshot.change_key != previous:
                    previous = snapshot.change_key
                    yield snapshot
                await asyncio.sleep(max(self.settings.poll_interval_ms / 1000, snapshot.retry_after_s))
        finally:
            await self.aclose()

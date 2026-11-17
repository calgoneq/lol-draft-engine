"""Official Riot API client and resumable shared MATCH-V5 cache."""
from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
import re
import time
from urllib.parse import quote

import httpx

from src.collector.rate_limiter import RateLimiter
from src.collector.storage import MatchStore
from src.common.config import AppConfig

from src.common.regions import PLATFORMS, match_platform


class RiotApiError(RuntimeError):
    def __init__(self, status: int, method: str):
        self.status, self.method = status, method
        super().__init__(f'Riot API {method}: HTTP {status}' if status else f'Riot API {method}: network or payload error')


class RiotAPI:
    def __init__(self, config: AppConfig, *, transport=None, sleep=asyncio.sleep, limiter_factory=None):
        if not config.riot_api_key:
            raise ValueError('RIOT_API_KEY is not configured')
        if PLATFORMS.get(config.league.platform) != config.league.routing:
            raise ValueError('League platform and regional routing do not match')
        self.config, self.sleep = config, sleep
        key = config.riot_api_key.get_secret_value()
        self.scope = hashlib.sha256(key.encode()).hexdigest()[:20]
        self.limiters: dict[str, RateLimiter] = {}
        self._factory = limiter_factory or (lambda: RateLimiter(utilization=config.collector.rate_limit_utilization))
        self.client = httpx.AsyncClient(headers={'X-Riot-Token':key}, timeout=config.collector.request_timeout_s,
                                        follow_redirects=False, trust_env=False, transport=transport)
        self.requests = 0
        self._resource_locks: dict[tuple, asyncio.Lock] = {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.client.aclose()

    async def get(self, host: str, path: str, method: str, params: dict | None = None):
        if host not in set(PLATFORMS) | set(PLATFORMS.values()) or not path.startswith(('/lol/', '/riot/')) or '?' in path or '#' in path:
            raise ValueError('Invalid Riot API destination')
        if host not in self.limiters:
            self.limiters[host] = self._factory()
        limiter = self.limiters[host]
        for attempt in range(self.config.collector.max_retries + 1):
            status = 0
            async with limiter.slot(method):
                try:
                    self.requests += 1
                    response = await self.client.get(f'https://{host}.api.riotgames.com{path}', params=params)
                    status = response.status_code
                    limiter.observe(method, response.headers, status)
                    if status == 200:
                        try:
                            payload = response.json()
                            if isinstance(payload, (dict, list)):
                                return payload
                        except ValueError:
                            pass
                        status = 0
                except httpx.HTTPError:
                    pass
            if status not in (0, 429, 500, 502, 503, 504) or attempt == self.config.collector.max_retries:
                raise RiotApiError(status, method) from None
            if status != 429:
                await self.sleep(min(2 ** attempt, 16))
        raise AssertionError('Unreachable')

    async def account(self, name: str, tag: str):
        data = await self.get(self.config.league.routing, f'/riot/account/v1/accounts/by-riot-id/{quote(name, safe="")}/{quote(tag, safe="")}', 'account.by_riot_id')
        if not isinstance(data, dict) or not isinstance(data.get('puuid'), str) or not data['puuid']:
            raise RiotApiError(0, 'account.by_riot_id')
        return data

    async def match_ids(self, puuid: str, *, start_time: int, end_time: int, limit: int = 500, routing: str | None = None):
        ids, seen, offset = [], set(), 0
        while len(ids) < limit:
            count = min(100, limit - len(ids))
            page = await self.get(routing or self.config.league.routing,
                f'/lol/match/v5/matches/by-puuid/{quote(puuid, safe="")}/ids', 'match.ids',
                {'queue':self.config.collector.queue_id, 'startTime':start_time, 'endTime':end_time, 'start':offset, 'count':count})
            if not isinstance(page, list) or any(not isinstance(x,str) or not re.fullmatch(r'[A-Z0-9]+_[0-9]+',x) for x in page):
                raise RiotApiError(0, 'match.ids')
            new = [x for x in page if x not in seen]
            for value in new:
                if value not in seen:
                    ids.append(value); seen.add(value)
            offset += len(page)
            if len(page) < count or not new:
                break
        return ids[:limit]

    async def resource(self, store: MatchStore, match_id: str, kind: str):
        key = (str(store.root.resolve()),store.scope,match_id,kind)
        lock = self._resource_locks.setdefault(key,asyncio.Lock())
        async with lock:
            return await self._resource(store,match_id,kind)

    async def _resource(self, store: MatchStore, match_id: str, kind: str):
        store.enqueue(match_id, PLATFORMS[match_platform(match_id)])
        cached = store.read(match_id, kind)
        def valid(data):
            return (isinstance(data,dict) and isinstance(data.get('metadata'),dict)
                    and data['metadata'].get('matchId') == match_id and isinstance(data.get('info'),dict)
                    and isinstance(data['info'].get('frames' if kind == 'timeline' else 'participants'),list))
        if valid(cached):
            if store.state(match_id)[f'{kind}_status'] != 'DONE':
                store.mark(match_id,kind,'DONE')
            return cached
        state = store.state(match_id)
        if state[f'{kind}_next_retry'] > time.time():
            return None
        suffix = '/timeline' if kind == 'timeline' else ''
        store.attempted(match_id, kind)
        try:
            data = await self.get(state['region'], f'/lol/match/v5/matches/{match_id}{suffix}', f'match.{kind}')
            if not valid(data):
                raise RiotApiError(0,f'match.{kind}')
        except RiotApiError as exc:
            store.mark(match_id, kind, 'MISSING' if exc.status == 404 else 'ERROR', f'http_{exc.status}', 3600 if exc.status == 404 else 120)
            if exc.status in (400,401,403):
                raise
            return None
        store.save(match_id, kind, data)
        return data


async def collect_meta(config: AppConfig, **kwargs) -> dict:
    from src.collector.meta import collect_meta as collect
    return await collect(config, **kwargs)

"""Conservative, header-driven admission. One shared limiter per API host/key.

A request holds the host lock until its response is accounted for. This avoids
oversubscribing newly discovered limits with in-flight calls. Hosts run independently.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import math
import time
from typing import Callable, Mapping


@dataclass
class Window:
    limit: int
    seconds: float
    count: int = 0
    reset_at: float = 0


def parse_windows(value: str) -> dict[float, int]:
    result = {}
    for entry in value.split(','):
        try:
            count, seconds = entry.strip().split(':')
            count, seconds = int(count), float(seconds)
            if count >= 0 and seconds > 0 and math.isfinite(seconds):
                result[seconds] = count
        except (ValueError, TypeError):
            continue
    return result


def retry_seconds(value: str | None, default: float = 120) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        try:
            result = (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return default
    return max(0, result) if math.isfinite(result) else default


class RateLimiter:
    def __init__(self, *, utilization: float = 0.9, clock: Callable = time.monotonic, sleep: Callable = asyncio.sleep):
        if not 0 < utilization <= 1:
            raise ValueError('utilization must be in (0, 1]')
        self.utilization, self.clock, self.sleep = utilization, clock, sleep
        self.app = {1.0: Window(20, 1), 120.0: Window(100, 120)}
        self.methods: dict[str, dict[float, Window]] = {}
        self.blocked_until = 0.0
        self.ready = asyncio.Event()
        self.ready.set()
        self._lock = asyncio.Lock()

    @asynccontextmanager
    async def slot(self, method: str):
        async with self._lock:
            while True:
                now = self.clock()
                windows = list(self.app.values()) + list(self.methods.get(method, {}).values())
                wait = max(0, self.blocked_until - now)
                for window in windows:
                    if now >= window.reset_at:
                        window.count, window.reset_at = 0, now + window.seconds
                    if window.count >= max(1, math.floor(window.limit * self.utilization)):
                        wait = max(wait, window.reset_at - now)
                if wait <= 0:
                    self.ready.set()
                    for window in windows:
                        window.count += 1
                    break
                await self.sleep(wait + 0.01)
            yield

    def observe(self, method: str, headers: Mapping[str, str], status: int) -> None:
        headers = {k.lower(): v for k, v in headers.items()}
        now = self.clock()
        for prefix, windows in (('app', self.app), ('method', self.methods.setdefault(method, {}))):
            limits = parse_windows(headers.get(f'x-{prefix}-rate-limit', ''))
            counts = parse_windows(headers.get(f'x-{prefix}-rate-limit-count', ''))
            for seconds, limit in limits.items():
                if limit > 0:
                    if seconds not in windows:
                        windows[seconds] = Window(limit, seconds, reset_at=now + seconds)
                    windows[seconds].limit = limit
            for seconds, count in counts.items():
                if seconds in windows:
                    window = windows[seconds]
                    if now >= window.reset_at:
                        window.count, window.reset_at = 0, now + seconds
                    # Never let an older/lower response count release local reservations.
                    window.count = max(window.count, count)
        if status == 429:
            self.blocked_until = max(self.blocked_until, now + retry_seconds(headers.get('retry-after')))
            # Block every coroutine on this host, even for service/unknown 429 types.
            self.ready.clear()

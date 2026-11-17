"""Durable deduplication and independent match/timeline retry states."""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import time

import polars as pl
from src.common.regions import PLATFORMS, match_platform


def atomic_parquet(frame: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix='.parquet.tmp')
    os.close(fd)
    try:
        frame.write_parquet(name, compression='zstd')
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


class MatchStore:
    def __init__(self, root: Path, scope: str):
        self.root, self.scope = root, scope
        root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(root / 'collector.sqlite', timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('''CREATE TABLE IF NOT EXISTS match_ids_queue (
            scope TEXT NOT NULL, match_id TEXT NOT NULL, region TEXT NOT NULL, discovered_at REAL NOT NULL,
            match_status TEXT NOT NULL DEFAULT 'PENDING', timeline_status TEXT NOT NULL DEFAULT 'PENDING',
            match_attempts INTEGER NOT NULL DEFAULT 0, timeline_attempts INTEGER NOT NULL DEFAULT 0,
            match_next_retry REAL NOT NULL DEFAULT 0, timeline_next_retry REAL NOT NULL DEFAULT 0,
            match_error TEXT, timeline_error TEXT, PRIMARY KEY (scope, match_id))''')
        columns = {r[1] for r in self.db.execute('PRAGMA table_info(match_ids_queue)')}
        if 'platform' not in columns:
            self.db.execute("ALTER TABLE match_ids_queue ADD COLUMN platform TEXT")
        for platform, region in PLATFORMS.items():
            self.db.execute("UPDATE match_ids_queue SET platform=?, region=? WHERE match_id LIKE ? AND (platform IS NULL OR platform!=? OR region!=?)",
                            (platform, region, platform.upper()+'_%', platform, region))
        self.db.commit()

    def close(self):
        self.db.close()

    def enqueue(self, match_id: str, region: str):
        if not re.fullmatch(r'[A-Z0-9]+_[0-9]+', match_id):
            raise ValueError('Malformed match ID')
        platform = match_platform(match_id)
        if region != PLATFORMS[platform]:
            raise ValueError('Match routing disagrees with platform prefix')
        self.db.execute('INSERT OR IGNORE INTO match_ids_queue(scope,match_id,region,platform,discovered_at) VALUES(?,?,?,?,?)',
                        (self.scope, match_id, region, platform, time.time()))
        self.db.commit()

    def state(self, match_id: str):
        return self.db.execute('SELECT * FROM match_ids_queue WHERE scope=? AND match_id=?', (self.scope, match_id)).fetchone()

    def _path(self, match_id: str, kind: str) -> Path:
        if kind not in ('match', 'timeline') or not re.fullmatch(r'[A-Z0-9]+_[0-9]+', match_id):
            raise ValueError('Invalid cache key')
        return self.root / 'cache' / self.scope / kind / f'{match_id}.json.gz'

    def read(self, match_id: str, kind: str):
        path = self._path(match_id, kind)
        try:
            with gzip.open(path, 'rt', encoding='utf-8') as f:
                return json.load(f)
        except (OSError, ValueError, EOFError):
            return None  # Interrupted/corrupt cache is fetched again.

    def save(self, match_id: str, kind: str, payload: dict):
        path = self._path(match_id, kind)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=path.parent, suffix='.tmp')
        os.close(fd)
        try:
            with gzip.open(name, 'wt', encoding='utf-8') as f:
                json.dump(payload, f, allow_nan=False)
            os.replace(name, path)
        finally:
            Path(name).unlink(missing_ok=True)
        self.mark(match_id, kind, 'DONE')

    def mark(self, match_id: str, kind: str, status: str, error: str | None = None, delay: float = 0):
        if kind not in ('match', 'timeline') or status not in ('PENDING','DONE','ERROR','MISSING'):
            raise ValueError('Invalid queue update')
        self.db.execute(f'''UPDATE match_ids_queue SET {kind}_status=?, {kind}_error=?,
            {kind}_next_retry=? WHERE scope=? AND match_id=?''',
            (status, error, time.time() + delay if delay else 0, self.scope, match_id))
        self.db.commit()

    def attempted(self, match_id: str, kind: str):
        if kind not in ('match','timeline'):
            raise ValueError('Invalid resource')
        self.db.execute(f'UPDATE match_ids_queue SET {kind}_attempts={kind}_attempts+1 WHERE scope=? AND match_id=?', (self.scope,match_id))
        self.db.commit()

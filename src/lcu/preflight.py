"""Bounded startup diagnostic: local files plus GET-only HTTPS on literal loopback."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import ssl
from zipfile import BadZipFile

import numpy as np
import polars as pl

from src.common.config import ARTIFACTS_DIR
from src.common.metadata import load_champion_traits, load_player_pool
from src.common.types import Role
from src.lcu.connector import LcuConnector, discover_credentials


def validate_artifacts(directory: Path):
    metadata=json.loads((directory/'metadata.json').read_text(encoding='utf-8'))
    if not isinstance(metadata,dict):raise ValueError('Invalid metadata')
    path=directory/'engine_cache.npz'
    if metadata.get('schema_version') not in (3,4):raise ValueError('Unsupported artifact schema')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=metadata['artifact_sha256']:
        raise ValueError('Artifact checksum mismatch')
    with np.load(path,allow_pickle=False) as arrays:
        ids=arrays['champion_ids'];roles=arrays['roles'];shape=(len(ids),5);nodes=len(ids)*5
        if ids.ndim!=1 or ids.dtype.kind not in 'iu' or not len(ids) or (ids<=0).any() or len(np.unique(ids))!=len(ids):
            raise ValueError('Invalid champion index')
        if roles.tolist()!=[r.value for r in Role]:raise ValueError('Invalid role index')
        expected={k:shape for k in ('base_logit','games','gd15_expected','gd15_n','gd15_std','base_std','otp_skew')}
        expected.update(opponent_delta=(nodes,nodes),ally_delta=(nodes,nodes),composition=(*shape,5),
            duration_wr=(*shape,3),duration_n=(*shape,3),tier_counts=(*shape,3),otp_n=(*shape,2))
        if metadata['schema_version']==4:expected['popularity_games']=shape
        for key,size in expected.items():
            value=arrays[key]
            if value.shape!=size or value.dtype.kind not in 'iuf':raise ValueError('Invalid artifact array')
        for key in ('base_logit','games','base_std','opponent_delta','ally_delta'):
            if not np.isfinite(arrays[key]).all():raise ValueError('Non-finite scoring input')
        if (arrays['games']<0).any():raise ValueError('Negative support')
    return dict(schema=metadata['schema_version'],champions=len(ids))


async def check_lcu(config, artifact_dir: Path, *, pool_path: Path | None = None, offline=False,
                    discover=None, transport=None):
    """No Riot web API, retries, queue actions or credential output. At most two LCU GETs."""
    checks=[]
    def add(name,status,message):checks.append(dict(name=name,status=status,message=message))
    try:
        artifact=validate_artifacts(artifact_dir)
        add('engine_cache.npz','OK',f"Spójny artefakt, schema {artifact['schema']}, {artifact['champions']} championów.")
    except (OSError, ValueError, KeyError, TypeError, BadZipFile):
        add('engine_cache.npz','FAIL','Brak, uszkodzenie lub niezgodność NPZ/metadata.json; wybierz poprawny --artifact-dir.')
    try:
        splits = pl.read_parquet(artifact_dir / 'splits.parquet', columns=['match_id', 'split', 'purged_overlap'])
        if (splits.schema != {'match_id': pl.String, 'split': pl.String, 'purged_overlap': pl.Boolean}
                or not splits.filter((pl.col('split') == 'matrix_train') & ~pl.col('purged_overlap')).height):
            raise ValueError('Invalid training splits')
        add('splits.parquet', 'OK', 'Dostępny podział gier dla wybranego artefaktu.')
    except (OSError, ValueError, pl.exceptions.PolarsError):
        add('splits.parquet', 'FAIL', 'Brak lub niepoprawny plik podziału gier; skopiuj splits.parquet razem z NPZ.')
    try:
        champion_map = json.loads((ARTIFACTS_DIR / 'champion_map.json').read_text(encoding='utf-8'))
        names, keys = champion_map['id_to_name'], champion_map['id_to_key']
        if not isinstance(names, dict) or not names or not isinstance(keys, dict):
            raise ValueError('Invalid champion map')
        if not all(int(champion_id) > 0 and isinstance(name, str) for champion_id, name in names.items()):
            raise ValueError('Invalid champion IDs or names')
        load_champion_traits()
        add('Metadane postaci', 'OK', 'Mapa i konfiguracja cech postaci są dostępne.')
    except (OSError, ValueError, KeyError, TypeError):
        add('Metadane postaci', 'FAIL', 'Brak lub uszkodzony champion_map.json albo config/champion_traits.json.')
    try:
        pool=load_player_pool(pool_path)
        active=[p for p in pool.pool if p.enabled]
        if not active or pool.primary_role is None or not any(p.role==pool.primary_role for p in active):
            raise ValueError('Missing primary pool')
        add('my_pool.json','OK',f"Poprawna pula: {len(active)} wpisów; główna rola {pool.primary_role.value}.")
    except (OSError, ValueError):
        add('my_pool.json','FAIL','Brak lub niepoprawny plik puli / brak aktywnego maina na głównej roli.')
    ssl_valid=True
    if config.lcu.ca_bundle:
        try:
            ssl.create_default_context(cafile=config.lcu.ca_bundle)
            add('SSL','OK','Poprawny plik CA; połączenie będzie wymagać weryfikacji certyfikatu.')
        except (OSError, ValueError):
            ssl_valid=False
            add('SSL','FAIL','Nie można wczytać skonfigurowanego CA; popraw lcu.ca_bundle. Bez automatycznego obejścia SSL.')
    else:
        add('SSL','WARN','HTTPS tylko 127.0.0.1; obecny tryb nie weryfikuje lokalnego certyfikatu CA.')
    files_ready=all(c['status']!='FAIL' for c in checks)
    phase=None;ready=False;diagnostics=[]
    if offline:
        add('LCU','SKIP','Tryb offline: proces, lockfile, handshake SSL i gotowość klienta nie zostały sprawdzone.')
    else:
        credentials=discover() if discover is not None else discover_credentials(config.league,diagnostics=diagnostics)
        if credentials is None:
            locked=any(d['status'] in ('permission_denied','unavailable','unreadable') for d in diagnostics)
            add('Lockfile/proces','FAIL',
                'Brak dostępnych danych LCU; możliwy start klienta lub brak dostępu. Ponów po zalogowaniu, sprawdź LOL_PATH.' if locked else
                'Nie znaleziono poprawnego lockfile/procesu LoL. Uruchom klienta, zaloguj się; w razie potrzeby ustaw LOL_PATH.')
        else:
            source=next((d['source'] for d in reversed(diagnostics) if d['status']=='ok'),'discovery')
            labels={'configured_lockfile':'lockfile z LOL_PATH','default_lockfile':'lockfile instalacji',
                    'process_lockfile':'lockfile procesu','process_arguments':'proces LeagueClient','discovery':'dane połączenia'}
            add('Lockfile/proces','OK',f"Wykryto {labels[source]}; token pozostaje wyłącznie w pamięci.")
            if ssl_valid:
                async with LcuConnector(config,discover=lambda:credentials,transport=transport) as connector:
                    snapshot=await connector.poll()
                phase=snapshot.gameflow_phase
                if snapshot.status=='ok':
                    add('LCU','OK',f'HTTPS i uwierzytelnienie działają; faza {phase}.')
                    ready=files_ready and phase in ('None','Lobby','Matchmaking','ReadyCheck','ChampSelect')
                    if not ready and files_ready:add('Lobby','WARN','Połączenie działa; zaczekaj na zakończenie gry lub przejście do lobby.')
                else:
                    reasons={'tls_failed':'Błąd SSL/TLS. Sprawdź lokalny certyfikat i konfigurację CA.',
                             'http_401':'Token LCU nieaktualny; ponów po pełnym starcie klienta.',
                             'http_403':'LCU odmówiło dostępu; ponów po pełnym starcie klienta.',
                             'http_429':'LCU ogranicza zapytania; odczekaj przed ponowieniem.',
                             'connection_failed':'Brak odpowiedzi LCU; klient mógł jeszcze nie wystartować lub zmienił port.'}
                    add('LCU','FAIL',reasons.get(snapshot.detail,'LCU chwilowo niedostępne lub zwróciło niepoprawny stan; ponów test.'))
            else:add('LCU','SKIP','Połączenie pominięte z powodu błędnej konfiguracji SSL.')
    return dict(checks=checks,discovery=diagnostics,offline=offline,local_files_ready=files_ready,
                ready=ready,gameflow_phase=phase,exit_code=0 if (files_ready if offline else ready) else 1)


def print_check(report):
    for check in report['checks']:
        print(f"[{check['status']}] {check['name']}: {check['message']}")
    if report['offline']:
        print('OFFLINE: pliki gotowe; połączenie LCU niezweryfikowane.' if report['local_files_ready'] else 'OFFLINE: popraw wskazane pliki.')
    else:
        print('GOTOWE: można uruchomić dashboard do obserwacji lobby/draftu.' if report['ready'] else 'NIEGOTOWE: sprawdź powyższe pozycje i ponów check-lcu.')

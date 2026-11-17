"""Offline, exploratory chronological diagnostics of one player's lane profile.

Run on the collection machine with cached MATCH-V5 payloads. No runtime model export.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

from src.common.config import ARTIFACTS_DIR, RAW_DATA_DIR
from src.common.files import write_json
from src.engine.personal_lane import lane_observations
from src.ml.cluster_bootstrap import ClusterBootstrap
from src.ml.metrics import metrics


# Conservative predeclared composition proxy. Builds and execution remain unknown.
FRONT_CHAMPIONS = (
    'Alistar', 'Amumu', 'Braum', 'Chogath', 'DrMundo', 'Galio', 'Gragas', 'KSante',
    'Leona', 'Malphite', 'Maokai', 'Nautilus', 'Nunu', 'Ornn', 'Poppy', 'Rammus',
    'Rell', 'Sejuani', 'Shen', 'Sion', 'Skarner', 'TahmKench', 'Taric', 'Zac',
)


def prior_lane_features(rows, window_days=90, prior_mass=20):
    """Walk forward using only completed earlier games of the same champion/role."""
    result = []
    for current in rows:
        history = [row for row in rows
                   if row['game_end_ms'] < current['game_start_ms']
                   and 0 <= current['game_start_ms'] - row['game_start_ms'] <= window_days * 86400000
                   and (row['champion_id'], row['role']) == (current['champion_id'], current['role'])]
        gold = np.array([row['gd_15'] for row in history])
        mass = len(gold) + prior_mass
        result.append([np.clip(gold.sum() / mass / 1000, -3, 3),
                       (np.count_nonzero(gold > 0) + prior_mass * .5) / mass, len(gold)])
    return np.asarray(result, dtype=float)


def split_indices(rows, fraction=.6):
    boundary = rows[int(len(rows) * fraction)]['game_start_ms']
    train = np.array([i for i, row in enumerate(rows)
                      if row['game_start_ms'] < boundary and row['game_end_ms'] < boundary])
    test = np.array([i for i, row in enumerate(rows) if row['game_start_ms'] >= boundary])
    return train, test, boundary


def grouped_outcomes(rows):
    result = []
    for scope in ('all', 'Xayah_BOTTOM'):
        selected = rows if scope == 'all' else [r for r in rows if (r['champion_id'], r['role']) == (498, 'BOTTOM')]
        for state in ('ahead', 'behind', 'even'):
            lane = [r for r in selected if ('ahead' if r['gd_15'] > 0 else 'behind' if r['gd_15'] < 0 else 'even') == state]
            for front in (None, 0, 1):
                group = lane if front is None else [r for r in lane if r['front_present'] == front]
                result.append(dict(scope=scope, lane=state, front=front, n=len(group),
                    wins=sum(r['win'] for r in group), wr=float(np.mean([r['win'] for r in group])) if group else None,
                    mean_gd15=float(np.mean([r['gd_15'] for r in group])) if group else None))
    return result


def load_fronts(rows, raw_root, front_ids):
    accepted = []
    missing = []
    for row in rows:
        paths = sorted((raw_root / 'cache').glob(f"*/match/{row['match_id']}.json.gz"))
        if not paths:
            missing.append(row['match_id'])
            continue
        with gzip.open(paths[0], 'rt', encoding='utf-8') as file:
            match = json.load(file)
        players = match['info']['participants']
        mine = [p for p in players if p['puuid'] == row['puuid'] and p['participantId'] == row['participant_id']]
        if match['metadata']['matchId'] != row['match_id'] or len(mine) != 1 or mine[0]['teamId'] != row['team_id']:
            raise ValueError('Cached match does not match private participant')
        allies = [p for p in players if p['teamId'] == row['team_id'] and p['participantId'] != row['participant_id']]
        if len(allies) != 4:
            raise ValueError('Incomplete allied lineup')
        # Only champion identities are read from other participants, never postgame tankiness.
        front = int(any(p['championId'] in front_ids for p in allies))
        accepted.append(dict(row, front_present=front))
    return accepted, missing


def run_diagnostics(private_dir, raw_root, output):
    games_path = private_dir / 'my_games.parquet'
    timeline_path = private_dir / 'my_timeline_features.parquet'
    games = pl.read_parquet(games_path).to_dicts()
    timelines = pl.read_parquet(timeline_path).to_dicts()
    if not games:
        raise ValueError('Private history is empty')
    as_of = max(row['game_end_ms'] for row in games) + 1
    protocol = dict(version=1, as_of_ms=as_of, window_days=90, frame_tolerance_ms=5000,
        train_fraction=.6, prior_mass=20, logistic_c=.25, bootstrap_repeats=2000, seed=16,
        bootstrap='UTC calendar days', front_champions=list(FRONT_CHAMPIONS),
        front_definition='at least one listed champion among the other four allies',
        profile='expanding earlier completed games, same champion/role, 90 days; neutral prior',
        baseline='champion-role indicators known in training',
        variants=['baseline', 'historical_lane', 'historical_lane_front_interaction'],
        feature_contract='draft identities and past games only; actual current GD15 used only in retrospective tables',
        inputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (games_path, timeline_path)})
    output.mkdir(parents=True, exist_ok=True)
    # Save choices before evaluating the later block. This is exploratory analysis of known history.
    write_json(output / 'protocol.json', protocol)
    observations = lane_observations(games, timelines, as_of_ms=as_of)
    mapping = json.loads((ARTIFACTS_DIR / 'champion_map.json').read_text(encoding='utf-8'))['id_to_key']
    front_ids = {int(cid) for cid, name in mapping.items() if name in FRONT_CHAMPIONS}
    rows, missing = load_fronts(observations, raw_root, front_ids)
    if len(rows) < 40:
        raise ValueError('Fewer than 40 valid games with cached lineups')
    train, test, boundary = split_indices(rows)
    profile = prior_lane_features(rows)
    labels = np.array([r['win'] for r in rows], dtype=float)
    if len(train) < 20 or len(test) < 10 or len(np.unique(labels[train])) != 2:
        raise ValueError('Need chronological train/test support and both outcomes in training')
    categories = sorted({(rows[i]['champion_id'], rows[i]['role']) for i in train})
    baseline = np.array([[(r['champion_id'], r['role']) == key for key in categories] for r in rows], dtype=float)
    front = np.array([r['front_present'] for r in rows])
    historic = np.column_stack([baseline, profile[:, 0], profile[:, 1] - .5])
    designs = dict(baseline=baseline, historical_lane=historic,
        historical_lane_front_interaction=np.column_stack([historic, front, front * (1 - profile[:, 1])]))
    test_rows = [rows[i] for i in test]
    days = np.array([r['game_start_ms'] // 86400000 for r in test_rows])
    bootstrap = ClusterBootstrap(days, repeats=2000)
    predictions = {}
    fitted = {}
    for name, design in designs.items():
        estimator = LogisticRegression(C=.25, l1_ratio=0, max_iter=2000, random_state=16)
        estimator.fit(design[train], labels[train])
        predictions[name] = estimator.predict_proba(design[test])[:, 1]
        fitted[name] = dict(coefficients=estimator.coef_[0].tolist(), intercept=estimator.intercept_[0])
    predictions['constant_train_prior'] = np.full(len(test), (labels[train].sum() + 1) / (len(train) + 2))
    differences = {
        'lane_vs_baseline': bootstrap.paired(labels[test], predictions['baseline'], predictions['historical_lane']),
        'front_vs_lane': bootstrap.paired(labels[test], predictions['historical_lane'], predictions['historical_lane_front_interaction']),
    }
    # Retrospective front association among games actually behind at minute 15.
    behind = [row for row in test_rows if row['gd_15'] < 0]
    front_association = None
    if behind and {row['front_present'] for row in behind} == {0, 1}:
        plan = ClusterBootstrap([r['game_start_ms'] // 86400000 for r in behind], repeats=2000)
        has_front = np.array([r['front_present'] for r in behind])
        wins = np.array([r['win'] for r in behind])
        sampled = plan.means(np.column_stack([wins * has_front, has_front, wins * (1 - has_front), 1 - has_front]))
        valid = (sampled[:, 1] > 0) & (sampled[:, 3] > 0)
        delta = sampled[valid, 0] / sampled[valid, 1] - sampled[valid, 2] / sampled[valid, 3]
        front_association = dict(delta_wr=float(wins[has_front == 1].mean() - wins[has_front == 0].mean()),
            low=float(np.quantile(delta, .025)), high=float(np.quantile(delta, .975)),
            valid_draws=int(valid.sum()), clusters=plan.summary)
    report = dict(protocol=protocol, raw_games=len(games), valid_lane_games=len(observations),
        missing_lineups=len(missing), train_n=len(train), test_n=len(test), boundary_ms=boundary,
        purged_n=len(rows) - len(train) - len(test), test_days=bootstrap.summary,
        metrics={name: metrics(labels[test], p) for name, p in predictions.items()},
        paired_differences=differences, front_association_when_behind=front_association,
        train_groups=grouped_outcomes([rows[i] for i in train]), test_groups=grouped_outcomes(test_rows),
        test_cold_start_n=int((profile[test, 2] == 0).sum()), fitted=fitted,
        limitations=['Known personal history, exploratory time holdout, not a new blind production gate',
            'One player, small role samples; UTC-day bootstrap does not remove all dependence',
            'Front champion proxy does not observe build or execution; associations are not causal',
            'Historical profiles update after completed holdout games; fitted coefficients stay frozen',
            'Current GD15 is post-draft information; only historical summaries could enter later utility'])
    write_json(output / 'report.json', report)
    print(json.dumps({key: report[key] for key in ('raw_games', 'valid_lane_games', 'missing_lineups', 'train_n', 'test_n',
        'paired_differences', 'front_association_when_behind')}, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--private-dir', type=Path, default=RAW_DATA_DIR / 'private')
    parser.add_argument('--raw-root', type=Path, default=RAW_DATA_DIR)
    parser.add_argument('--output', type=Path, default=ARTIFACTS_DIR / 'personal-diagnostics')
    args = parser.parse_args()
    run_diagnostics(args.private_dir, args.raw_root, args.output)

"""League draft dashboard, metadata, LCU diagnostics, Riot collection and chronological ETL."""
from __future__ import annotations

import argparse
import asyncio
import importlib
from importlib.metadata import version
from pathlib import Path
import sys

import httpx

from src.collector.ddragon import build_champion_map, fetch_item_data
from src.collector.patch_diff import build_patch_report
from src.common.config import ARTIFACTS_DIR, load_config
from src.common.files import write_json
from src.common.metadata import load_champion_traits, load_player_pool


def check_setup() -> None:
    config = load_config()
    pool, traits = load_player_pool(), load_champion_traits()
    print(f'Python {sys.version.split()[0]}')
    for package, module in (
        ('httpx', 'httpx'), ('psutil', 'psutil'), ('polars', 'polars'),
        ('numpy', 'numpy'), ('pydantic', 'pydantic'), ('rich', 'rich'),
        ('scikit-learn', 'sklearn'), ('lightgbm', 'lightgbm'), ('python-dotenv', 'dotenv'),
    ):
        importlib.import_module(module)
        print(f'  {package} {version(package)}: OK')
    print(f'Configuration: OK ({config.league.platform} / {config.league.routing})')
    print(f'Pool: {len(pool.pool)} entries; traits: {len(traits.traits)} explicit champions')
    if pool.game_name == 'Player':
        print('Player profile is still the example; edit config/my_pool.json before personal collection.')
    print('Riot API key: ' + ('configured (not verified)' if config.riot_api_key else 'not configured (not needed for metadata)'))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    subparsers.add_parser('check', help='Validate local configuration and import runtime dependencies')
    metadata = subparsers.add_parser('metadata', help='Fetch public metadata and generate patch discount report')
    metadata.add_argument('--version', help='Exact current Data Dragon build, e.g. 16.22.1')
    metadata.add_argument('--previous-version', help='Exact earlier patch build; otherwise selected automatically')
    metadata.add_argument('--output-dir', type=Path, default=ARTIFACTS_DIR)
    metadata.add_argument('--overrides', type=Path, help='Alternative reviewed patch-note overrides JSON')
    preflight = subparsers.add_parser('check-lcu', help='Check local artifacts, pool, lockfile/process and loopback HTTPS before a game')
    preflight.add_argument('--artifact-dir', type=Path, default=ARTIFACTS_DIR/'16.22')
    preflight.add_argument('--offline', action='store_true', help='Validate files and SSL configuration only; no sockets or process discovery')
    lcu = subparsers.add_parser('lcu', help='Watch local LCU state changes (GET only)')
    lcu.add_argument('--once', action='store_true', help='Read one snapshot and exit')
    lcu.add_argument('--capture', type=Path, help='Create an anonymized JSONL capture; never overwrites')
    replay = subparsers.add_parser('replay', help='Replay a synthetic scenario or anonymous capture offline')
    replay.add_argument('path', type=Path)
    history = subparsers.add_parser('history', help='Collect configured private ranked games and timelines')
    history.add_argument('--limit', type=int, help='Maximum recent match IDs (default configured 500)')
    history.add_argument('--data-dir', type=Path, help='Override raw cache and output directory')
    meta = subparsers.add_parser('collect-meta', help='Collect a bounded ranked cohort for one patch')
    meta.add_argument('--patch', required=True, help='Game patch, e.g. 16.22')
    meta.add_argument('--max-matches', type=int, default=1000, help='New processing attempts per regional cluster per run; already accepted games are skipped')
    meta.add_argument('--max-players', type=int, default=50)
    meta.add_argument('--matches-per-player', type=int, default=20)
    meta.add_argument('--timeline-limit', type=int)
    meta.add_argument('--include-diamond', action='store_true')
    meta.add_argument('--diamond-pages', type=int, default=1, help='Bounded Diamond I pagination')
    meta.add_argument('--history-days', type=int, help='Meta discovery window; private history is unchanged')
    meta.add_argument('--target-games', type=int, help='Stop at this total of accepted patch matches')
    meta.add_argument('--data-dir', type=Path)
    meta.add_argument('--platforms', nargs='+', help='Platforms sharing one API client; max-matches per cluster, max-players per platform')
    meta.add_argument('--dry-run', action='store_true', help='Offline inventory only; no requests or writes')
    build = subparsers.add_parser('build-matrices', help='Build frozen aggregates and temporal evaluation data')
    build.add_argument('--patch', required=True)
    build.add_argument('--games', help='Parquet path or quoted glob (default: collected meta games)')
    build.add_argument('--timelines', help='Parquet path or quoted glob')
    build.add_argument('--output-dir', type=Path)
    build.add_argument('--matrix-platforms', nargs='+', help='Optional matrix-training region control; temporal splits/evaluation stay global')
    build.add_argument('--previous-artifact', type=Path, help='Enforce a fresh test after this previously evaluated artifact (default: patch artifact)')
    subparsers.add_parser('history-report', help='Summarize local Riot games, roles and champions')
    engine_check = subparsers.add_parser('engine-check', help='Inspect private Bayes, activity and safe fallback support')
    engine_check.add_argument('--artifact-dir', type=Path, default=ARTIFACTS_DIR/'16.22')
    engine_replay = subparsers.add_parser('engine-replay', help='Run the NumPy engine on recorded/synthetic draft states')
    engine_replay.add_argument('path', type=Path)
    engine_replay.add_argument('--artifact-dir', type=Path, default=ARTIFACTS_DIR/'16.22')
    engine_replay.add_argument('--role', choices=['TOP','JUNGLE','MIDDLE','BOTTOM','UTILITY'], help='Explicit replay-only role override')
    benchmark = subparsers.add_parser('benchmark', help='Benchmark the full in-memory Phase 3 analysis')
    benchmark.add_argument('--artifact-dir', type=Path, default=ARTIFACTS_DIR/'16.22')
    benchmark.add_argument('--iterations', type=int, default=50)
    dashboard = subparsers.add_parser('dashboard', help='Four-panel read-only Rich dashboard, live LCU or offline replay')
    dashboard.add_argument('--artifact-dir', type=Path, default=ARTIFACTS_DIR/'16.22')
    dashboard.add_argument('--replay', type=Path, help='Replay a synthetic JSON scenario or anonymous JSONL capture')
    dashboard.add_argument('--role', choices=['TOP','JUNGLE','MIDDLE','BOTTOM','UTILITY'], help='Explicit replay-only role override')
    dashboard.add_argument('--interval', type=float, default=1., help='Seconds between changed replay states (0–60)')
    dashboard.add_argument('--once', action='store_true', help='Display the first snapshot and exit')
    training = subparsers.add_parser('train-phase5', help='Fit chronological weights/residual and evaluate frozen blind-test gates')
    training.add_argument('--artifact-dir', type=Path, default=ARTIFACTS_DIR/'16.22')
    training.add_argument('--compare-eu-artifact', type=Path, help='Run predeclared transfer study against a separately frozen EU-only artifact')
    args = parser.parse_args(argv)
    try:
        if args.command == 'check':
            check_setup()
        elif args.command == 'check-lcu':
            from src.lcu.preflight import check_lcu, print_check
            report = asyncio.run(check_lcu(load_config(), args.artifact_dir, offline=args.offline))
            print_check(report)
            return report['exit_code']
        elif args.command == 'lcu':
            from src.lcu.cli import run_lcu
            asyncio.run(run_lcu(load_config(), once=args.once, capture=args.capture))
        elif args.command == 'replay':
            from src.lcu.cli import run_replay
            run_replay(args.path)
        elif args.command == 'history-report':
            from src.collector.history_report import history_report
            from src.common.config import RAW_DATA_DIR
            print(history_report(RAW_DATA_DIR/'private',ARTIFACTS_DIR/'champion_map.json'))
        elif args.command == 'engine-check':
            from src.engine.cli import engine_check
            engine_check(args.artifact_dir)
        elif args.command == 'engine-replay':
            from src.engine.cli import engine_replay
            engine_replay(args.artifact_dir,args.path,args.role)
        elif args.command == 'benchmark':
            from src.engine.cli import benchmark
            benchmark(args.artifact_dir,args.iterations)
        elif args.command == 'dashboard':
            from src.tui.dashboard import run_dashboard
            asyncio.run(run_dashboard(load_config(),args.artifact_dir,replay_path=args.replay,
                                      role=args.role,interval=args.interval,once=args.once))
        elif args.command == 'train-phase5':
            import json
            from src.ml.pipeline import train_phase5
            if args.compare_eu_artifact:
                from src.ml.transfer_study import train_transfer_study
                report=train_transfer_study(args.artifact_dir,args.compare_eu_artifact,load_config(),update_settings=True)
            else:
                report=train_phase5(args.artifact_dir,load_config(),update_settings=True)
            print(json.dumps({k:report[k] for k in ('actual_samples','engine_accepted','ml_accepted','dodge_accepted','metrics','paired_residual_vs_engine','dodge_tail')},indent=2))
        elif args.command == 'history':
            from src.collector.my_history import collect_history
            from src.common.config import RAW_DATA_DIR
            import json
            result = asyncio.run(collect_history(load_config(), load_player_pool(), limit=args.limit,
                                                 root=args.data_dir or RAW_DATA_DIR,
                                                 progress=lambda message: print(message, flush=True)))
            print(json.dumps(result, indent=2))
        elif args.command == 'collect-meta':
            from src.collector.riot_api import collect_meta
            from src.common.config import RAW_DATA_DIR
            import json
            result = asyncio.run(collect_meta(load_config(), patch=args.patch, root=args.data_dir or RAW_DATA_DIR,
                max_matches=args.max_matches, max_players=args.max_players, matches_per_player=args.matches_per_player,
                timeline_limit=args.timeline_limit, include_diamond=args.include_diamond,
                diamond_pages=args.diamond_pages,history_days=args.history_days,target_games=args.target_games,
                platforms=args.platforms,dry_run=args.dry_run,
                progress=lambda message: print(message, flush=True)))
            print(json.dumps(result, indent=2))
        elif args.command == 'build-matrices':
            from src.etl.build_matrices import build_matrices
            from src.etl.features import patch_of
            from src.common.config import RAW_DATA_DIR
            patch = patch_of(args.patch)
            root = RAW_DATA_DIR / 'meta' / f'patch={patch}'
            timelines = args.timelines or (str(root / 'timelines/*.parquet') if list((root / 'timelines').glob('*.parquet')) else None)
            settings = load_config().engine
            import json
            prior=args.previous_artifact or ARTIFACTS_DIR/patch
            prior_manifest=prior/'phase5/model.json'
            fresh_after=json.loads(prior_manifest.read_text())['available_after_ms'] if prior_manifest.exists() else None
            result = build_matrices(args.games or str(root / 'games/*.parquet'), args.output_dir or ARTIFACTS_DIR / patch,
                                    patch=patch, timelines_path=timelines,
                                    pair_shrinkage=settings.pair_shrinkage_constant,
                                    side_prior_matches=settings.side_prior_matches,
                                    gd15_prior_observations=settings.gd15_prior_observations,
                                    cohort_path=root/'cohort.parquet' if (root/'cohort.parquet').exists() else None,
                                    base_prior_mass=settings.base_prior_mass,diamond_prior_cap=settings.diamond_prior_cap,test_not_before_ms=fresh_after,matrix_platforms=args.matrix_platforms)
            print(f'Built {len(result["champion_ids_order"])} champions; temporal split: {result["split"]}')
        elif args.command == 'metadata':
            load_config()
            report = build_patch_report(args.version, args.previous_version, overrides_path=args.overrides)
            items = fetch_item_data(report.current_version)
            champions = build_champion_map(report.current_version, args.output_dir / 'champion_map.json')
            write_json(args.output_dir / 'items.json', items)
            write_json(args.output_dir / 'patch_diff.json', report.model_dump(mode='json'))
            print(f'{report.previous_version} -> {report.current_version}: {len(champions["id_to_name"])} champions, '
                  f'{len(report.changes)} with detected/reviewed changes')
            print(f'Coverage: {report.coverage}; item-to-champion effects are not inferred.')
            print(f'Artifacts: {args.output_dir.resolve()}')
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError, ImportError, RuntimeError, httpx.HTTPError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

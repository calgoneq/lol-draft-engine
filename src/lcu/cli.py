"""Small LCU diagnostic CLI; the Rich dashboard is available via main.py dashboard."""
from pathlib import Path

from src.common.config import AppConfig
from src.lcu.capture import CaptureWriter, replay
from src.lcu.connector import LcuConnector, LcuSnapshot


def print_snapshot(snapshot: LcuSnapshot) -> None:
    state = snapshot.state
    if snapshot.status != 'ok':
        print(f'LCU: {snapshot.status} ({snapshot.detail or "recorded status"})', flush=True)
        return
    if not state.is_in_champ_select:
        print(f'LCU: {snapshot.gameflow_phase}', flush=True)
        return
    side = state.my_side.value if state.my_side else 'UNKNOWN'
    role = state.local_role.value if state.local_role else 'UNKNOWN'
    print(f'Draft: {state.phase} | side={side} | role={role} | hash={state.last_update_hash[:12]}', flush=True)
    for label, team in (('Allies', state.my_team), ('Enemies', state.their_team)):
        players = ', '.join(
            f'{p.cell_id}:champ={p.champion_id},hover={p.hover_champion_id},order={p.pick_order},{"locked" if p.is_locked else "unlocked"}' for p in team
        )
        print(f'  {label}: {players}', flush=True)
    print(f'  Bans: {state.my_bans} / {state.their_bans}; observed locks: {len(state.pick_history)}', flush=True)
    if state.pick_order_swaps or state.trades:
        print(f'  Pick-order requests: {[(s.cell_id, s.state) for s in state.pick_order_swaps]}; '
              f'trade requests: {[(s.cell_id, s.state) for s in state.trades]}', flush=True)
    if state.warnings:
        print('  Notes: ' + ', '.join(state.warnings), flush=True)
    if not state.history_complete:
        print('  History: attached after locks; earlier swaps may be unobserved.', flush=True)


async def run_lcu(config: AppConfig, *, once: bool = False, capture: Path | None = None) -> None:
    writer = CaptureWriter(capture) if capture is not None else None
    try:
        async with LcuConnector(config) as connector:
            if once:
                snapshot = await connector.poll()
                print_snapshot(snapshot)
                if writer:
                    writer.write(snapshot)
            else:
                async for snapshot in connector.watch():
                    print_snapshot(snapshot)
                    if writer:
                        writer.write(snapshot)
    finally:
        if writer:
            writer.close()


def run_replay(path: Path) -> None:
    previous = None
    for snapshot in replay(path):
        if snapshot.change_key != previous:
            print_snapshot(snapshot)
            previous = snapshot.change_key

"""Diagnostic engine commands and reproducible timing; Rich UI lives in src.tui."""
import json
import gc
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from src.common.config import ARTIFACTS_DIR, load_config
from src.common.metadata import load_player_pool
from src.common.types import DraftState, PlayerSlot, Role, TeamSide
from src.engine.loaders import load_engine
from src.engine.simulator import Simulator, DraftAnalyzer
from src.lcu.capture import replay
from src.lcu.session_parser import semantic_hash
from src.tui.formatting import gold, signed


def replay_state(snapshot,local_role=None):
    """Explicit replay override, preserving unique ally roles and hashing the edited state."""
    state=snapshot.state.model_copy(deep=True)
    if local_role is not None and state.is_in_champ_select:
        new=Role(local_role);old=state.local_role
        for player in state.my_team:
            if player.is_local_player:player.assigned_position=new
            elif player.assigned_position==new:player.assigned_position=old
        state.local_role=new
        state.last_update_hash=semantic_hash(state)
    return state


def bootstrap(artifact_dir):
    config=load_config();model=load_engine(artifact_dir,config)
    return Simulator(model,load_player_pool(),config.engine)


def engine_check(artifact_dir):
    simulator=bootstrap(artifact_dir)
    model=simulator.model
    report={k:v for k,v in model.personal.summary.items() if k!='groups'}
    report.update(training=model.data.metadata['split'],ban_observed_matches=model.data.metadata['ban_observed_matches'],
                  calibrated_global_full_draft=bool(model.data.metadata.get('calibrated',False)),
                  phase5_status=model.data.metadata.get('phase5_status','not_trained'),
                  ml_enabled=model.ml_runtime is not None,dodge_enabled=simulator.settings.dodge_enabled,
                  pool_activity=[dict(champion_id=p.champion_id,**simulator.activity.entry(p),
                      **simulator.personal_lane.get(p.champion_id, p.role.value)) for p in simulator.pool.pool],
                  safe_meta_candidates={r.value:len(simulator._safe_meta(i)) for i,r in enumerate(Role) if r!=simulator.pool.primary_role})
    print(json.dumps(report,indent=2,ensure_ascii=False))


def engine_replay(artifact_dir,path,local_role=None):
    simulator=bootstrap(artifact_dir);analyzer=DraftAnalyzer(simulator)
    names=json.loads((ARTIFACTS_DIR/'champion_map.json').read_text())['id_to_name']
    previous=None
    for snapshot in replay(path):
        if snapshot.change_key==previous:continue
        previous=snapshot.change_key
        state=replay_state(snapshot,local_role)
        report=analyzer.update(state)
        if not report['active']:
            print(f'Engine: {snapshot.status} / {snapshot.gameflow_phase}');continue
        status='calibrated global scope' if report['calibrated'] else 'outside validated calibration scope'
        probability='unknown side' if report['p_win'] is None else f"{100*report['p_win']:.1f}% ({status})"
        print(f"Draft {state.phase}: P(win)={probability}; personal history={simulator.model.personal.summary['games_used']} games")
        local=next((r for r in report['recommendations'] if r['team']==0 and r['cell_id']==state.local_player_cell_id),None)
        if local:
            print(f"  {local['role']} / {local['mode']}: {local['reason'] or 'OK'}")
            for r in local['top_picks']:
                p='?' if r['p_win'] is None else f"{r['p_win']:.3f}"
                stale=' / mało grane ostatnio' if r['activity'] and not r['activity']['recently_practiced'] else ''
                print(f"  {names.get(str(r['champion_id']),r['champion_id'])}: p_win={p}, GD15={gold(r['expected_gd15'])}, utility={r['recommendation_utility']:.4f}{stale}")
        for r in report['wildcard']['top_picks']:
            p='—' if r['p_win'] is None else f"{r['p_win']:.3f}"
            print(f"  Wildcard: {names.get(str(r['champion_id']),r['champion_id'])}: "
                  f"p_win={p}, Δ={signed(r['p_win_gain'],scale=100,suffix=' pp',digits=1)}, "
                  f"GD15={gold(r['expected_gd15'])} ({r['trigger']})")
        attribution=report['attribution'];error=abs(sum(attribution['values'])+attribution['baseline']-attribution['total'])
        print(f"  Shapley: {attribution['coalitions']} coalitions, sum error={error:.2e}; observed events={len(report['pick_events'])}")


def benchmark(artifact_dir,iterations=50):
    if iterations<10:raise ValueError('Use at least 10 iterations')
    simulator=bootstrap(artifact_dir)
    scenarios={}
    for role in (Role.BOTTOM,Role.TOP,Role.MIDDLE,Role.JUNGLE,Role.UTILITY):
        index=list(Role).index(role)
        state=DraftState(is_in_champ_select=True,my_side=TeamSide.BLUE,local_role=role,local_player_cell_id=index,
            my_team=[PlayerSlot(cell_id=i,assigned_position=r,is_local_player=i==index) for i,r in enumerate(Role)],
            their_team=[PlayerSlot(cell_id=i+5) for i in range(5)],history_complete=True)
        scenarios[role.value]=state
    results={}
    gc_time=[0.]
    gc_start=[0.]
    def record_gc(phase, info):
        if phase=='start':gc_start[0]=perf_counter()
        else:gc_time[0]+=perf_counter()-gc_start[0]
    for label,state in scenarios.items():
        for _ in range(3):simulator.analyze(state)
        values=[];cpu_values=[];slow=[];gc_values=[]
        gc.callbacks.append(record_gc)
        try:
            for i in range(iterations):
                gc_before=gc_time[0];cpu_start=process_time();start=perf_counter()
                simulator.analyze(state)
                wall=(perf_counter()-start)*1000;cpu=(process_time()-cpu_start)*1000
                elapsed_gc=(gc_time[0]-gc_before)*1000
                values.append(wall);cpu_values.append(cpu);gc_values.append(elapsed_gc)
                if wall>50:slow.append(dict(iteration=i,wall_ms=round(wall,3),cpu_ms=round(cpu,3),gc_ms=round(elapsed_gc,3)))
        finally:
            gc.callbacks.remove(record_gc)
        results[label]={'median_ms':round(float(np.median(values)),3),'p95_ms':round(float(np.percentile(values,95)),3),
                        'max_ms':round(max(values),3),'cpu_p95_ms':round(float(np.percentile(cpu_values,95)),3),
                        'over_50ms':sum(v>50 for v in values),'slow_cycles':slow,'gc_total_ms':round(sum(gc_values),3)}
    report=dict(iterations=iterations,champions=len(simulator.data.champion_ids),training_matches=simulator.data.metadata['split']['counts']['matrix_train'],
                scope='full analyze: flex, 10 slots, pool CVaR, Wildcard, bans, exact 1024-coalition Shapley; bootstrap IO excluded',
                scenarios=results,within_50ms_p95=all(r['p95_ms']<50 for r in results.values()))
    print(json.dumps(report,indent=2))
    return report

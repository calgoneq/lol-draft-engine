"""Four-panel read-only dashboard. Analysis and refresh occur only on semantic changes."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
import json
from math import isfinite
from pathlib import Path
from time import monotonic

from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from src.common.config import ARTIFACTS_DIR, AppConfig
from src.common.types import Role
from src.engine.cli import bootstrap, replay_state
from src.engine.simulator import DraftAnalyzer
from src.lcu.capture import replay
from src.lcu.connector import LcuConnector, LcuSnapshot
from src.lcu.session_parser import semantic_hash, object_or_empty, integer
from src.tui.formatting import gold, probability, signed

ROLE_SHORT = {'TOP':'TOP','JUNGLE':'JG','MIDDLE':'MID','BOTTOM':'BOT','UTILITY':'SUP'}


@dataclass
class SessionCounter:
    """Only observed ranked game starts; no inference of fatigue, wins, or dodges."""
    started_at: float | None = None
    seen_ids: set[int] = field(default_factory=set)
    games: int = 0
    active_game: int | None = None
    last_end: float | None = None
    elapsed_minutes: int = 0

    def observe(self, snapshot: LcuSnapshot, now: float):
        if self.started_at is None:
            self.started_at = now
        if snapshot.status == 'ok':
            data = object_or_empty(object_or_empty(snapshot.gameflow).get('gameData'))
            game_id = integer(data.get('gameId')) or snapshot.state.game_id
            queue = integer(object_or_empty(data.get('queue')).get('id',snapshot.state.queue_id),-1)
            if snapshot.gameflow_phase == 'InProgress' and queue == 420 and game_id:
                if game_id not in self.seen_ids:
                    if self.last_end is not None and now-self.last_end >= 3600:
                        self.started_at, self.games = now, 0
                    self.seen_ids.add(game_id)
                    self.games += 1
                self.active_game = game_id
            elif self.active_game and snapshot.gameflow_phase in {
                'EndOfGame','PreEndOfGame','WaitingForStats','Lobby','Matchmaking','ChampSelect','None'
            }:
                self.last_end, self.active_game = now, None
        self.elapsed_minutes = int(max(0, now-self.started_at)//60)

    @property
    def label(self):
        return f'Sesja: {self.games} gier rozpoczętych · {self.elapsed_minutes} min (obserw.)'


class Dashboard:
    def __init__(self, simulator, names: dict[str, str], *, replay_mode=False, role=None, clock=monotonic):
        self.analyzer = DraftAnalyzer(simulator)
        self.names = names
        self.replay_mode, self.role, self.clock = replay_mode, role, clock
        self.session = SessionCounter()
        self.snapshot = None
        self.report = {'active':False}
        self.last_key = None
        self.update_count = 0

    def name(self, champion_id):
        return self.names.get(str(champion_id), f'#{champion_id}') if champion_id else '—'

    def consume(self, snapshot: LcuSnapshot) -> bool:
        state = replay_state(snapshot, self.role) if self.replay_mode else snapshot.state
        snapshot = replace(snapshot, state=state)
        key = (snapshot.status, snapshot.gameflow_phase, semantic_hash(state), snapshot.detail,
               *snapshot.change_key[-2:])
        if key == self.last_key:
            return False
        self.last_key, self.snapshot = key, snapshot
        self.session.observe(snapshot, self.clock())
        try:
            self.report = self.analyzer.update(state)
        except ValueError:
            # No stale predictions after an inconsistent transient LCU role/slot assignment.
            self.report = {'active':False,'error':'Niespójny stan draftu — czekam na kolejną zmianę.'}
            self.analyzer = DraftAnalyzer(self.analyzer.simulator)
        self.update_count += 1
        return True

    def _status(self):
        snapshot, report = self.snapshot, self.report
        if snapshot is None:
            return Panel('Oczekiwanie na pierwszy stan…', title='Stan draftu', border_style='cyan')
        state = snapshot.state
        mode = 'REPLAY' if self.replay_mode else 'LIVE LCU'
        body = Text(f'{mode} · {snapshot.gameflow_phase} · {state.phase}\n', style='bold cyan')
        if snapshot.status != 'ok':
            messages = {'disconnected':'Klient LoL nie jest uruchomiony.',
                        'unavailable':'LCU chwilowo niedostępne — ponawiam połączenie.',
                        'error':'Nie udało się odczytać bieżącego draftu.'}
            body.append(messages.get(snapshot.status,'Oczekiwanie na LCU.'), style='yellow')
        elif not report['active']:
            body.append(report.get('error','Oczekiwanie na wybór postaci.'), style='yellow')
        else:
            locks = sum(p.is_locked for p in state.my_team+state.their_team)
            body.append(f"Strona: {state.my_side.value if state.my_side else 'nieznana'} · "
                        f"Rola: {state.local_role.value if state.local_role else 'nieznana'} · Locki: {locks}/10\n")
            label = 'skalibrowane' if report['calibrated'] else 'NIEKALIBROWANE'
            body.append(f"P(win) {probability(report['p_win'])}  ·  {label}\n", style='bold yellow' if not report['calibrated'] else 'bold')
            body.append(f"GD@15 · Ty {gold(report['personal_gd15'])} (n={report['personal_gd15_n']})"
                        f" | Meta {gold(report['expected_gd15'])} (n={report['gd15_n']})\n")
            if locks == 0:
                body.append('Pusty draft: wynik bazowy, bez informacji o kompozycjach.\n', style='dim')
            if report['dodge_warning']:
                body.append('ALERT: P(win) poniżej progu Dodge.\n', style='bold red')
            elif not report['calibrated']:
                body.append('Alert Dodge wyłączony: brak walidacji tego scenariusza.\n', style='dim')
            elif not self.analyzer.simulator.settings.dodge_enabled:
                body.append('Alert Dodge wyłączony: zbyt małe wsparcie w ogonie.\n',style='dim')
            body.append('ML Check: '+('wyłączone' if not report['ml']['enabled'] else
                        'tylko kompletne scenariusze' if not report['ml']['batch_size'] else f"batch {report['ml']['batch_size']} · {report['ml']['inference_ms']:.1f} ms")+'\n',style='dim')
            if not state.local_role:
                body.append('Nieznana rola: osobiste rekomendacje wstrzymane.\n', style='yellow')
            if state.my_side is None:
                body.append('Nieznana strona: P(win) pozostaje nieznane.\n', style='yellow')
            if not state.history_complete:
                body.append('Historia locków niepełna — część Δ / Regret jest nieznana.\n', style='yellow')
            if 'sparse_global_support' in report['warnings']:
                body.append('Mała próba dla części wybranych postaci.\n', style='yellow')
            if state.warnings:
                body.append('Stan LCU zawiera niepewne dane; zachowano nieznane wartości.\n', style='yellow')
            body.append(f"Ty: średnia z {report['personal_gd15_window_days']} dni; Meta: wygładzona prognoza.\n"
                        'n = poprawne obserwacje @15; utility ≠ P(win).', style='dim')
        return Panel(body, title='1 · Stan draftu i alerty', subtitle=self.session.label,
                     subtitle_align='right', border_style='cyan')

    def _pick_table(self, picks):
        table = Table(box=box.SIMPLE, expand=True, padding=(0,1), show_edge=False)
        for title in ('Champion','P(win)','Moje GD15','Meta GD15','Utility','ML Check'):
            table.add_column(title, justify='left' if title=='Champion' else 'right', no_wrap=title!='Champion')
        for pick in picks:
            activity = pick.get('activity') or {}
            name = self.name(pick['champion_id'])
            if activity and not activity.get('recently_practiced'):
                name += ' *'
            table.add_row(Text(name), probability(pick['p_win']),
                          f"{gold(pick.get('personal_gd15'))} ({pick.get('personal_gd15_n', 0)})",
                          f"{gold(pick['expected_gd15'])} ({pick['gd15_n']})",
                          f"{pick['recommendation_utility']:.3f}",probability(pick.get('ml_p_win')))
        return table

    def _ranking(self):
        report = self.report
        if not report['active']:
            return Panel('Rekomendacje pojawią się w drafcie.', title='2 · Twoje opcje', border_style='green')
        state = self.snapshot.state
        local = next((r for r in report['recommendations'] if r['team']==0 and r['cell_id']==state.local_player_cell_id),None)
        ban_phase = state.bans_open
        parts = []
        if ban_phase:
            parts.append(Text('Bany 0/10 · względna siła rekomendacji', style='bold'))
            parts.append(Text('  ·  '.join(f"{self.name(p['champion_id'])} {p['score_0_to_10']:.1f}/10" for p in report['bans'][:5])
                              or 'Brak dodatniej wartości banu w ocenionych scenariuszach.'))
            parts.append(Text('Po odjęciu korzyści utraconej przez naszą drużynę.',style='dim'))
        if local:
            title = 'Auto-Fill Safe · Top 5' if local['mode']=='Auto-Fill Safe' else 'Twoja pula'
            parts.append(Text(title+(' · porównanie po locku' if local['locked'] else ''), style='bold green'))
            parts.append(self._pick_table(local['top_picks']))
            if local['top_picks']:
                leader=local['top_picks'][0]
                parts.append(Text(f"Dlaczego {self.name(leader['champion_id'])}: {leader.get('reason','—')}",style='dim',no_wrap=True,overflow='ellipsis'))
            if not local['top_picks']:
                parts.append(Text('Brak dostępnych opcji w puli / nieznana rola.', style='yellow'))
            elif local['reason']=='insufficient_safe_meta_support':
                parts.append(Text('Za mało bezpiecznych kandydatów, by pokazać pełne Top 5.', style='yellow'))
            if any(p.get('activity') and not p['activity']['recently_practiced'] for p in local['top_picks']):
                parts.append(Text('* mało grane ostatnio; nie jest to kara do P(win).',style='dim'))
        wildcard = report['wildcard']
        if wildcard['top_picks']:
            why = ("brak dostępnego maina" if wildcard['pool_options']==0 else f"pula ma mniej niż {wildcard['min_pool_options']} opcje") if wildcard['reason']=='pool_depleted' else 'przewaga nad najlepszym P(win) z puli'
            parts.append(Text(f'Wildcard · {why}', style='bold magenta'))
            for pick in wildcard['top_picks']:
                parts.append(Text(f"{self.name(pick['champion_id'])} · {probability(pick['p_win'])} · "
                    f"GD15 Ty {gold(pick.get('personal_gd15'))} ({pick.get('personal_gd15_n', 0)}) / "
                    f"Meta {gold(pick['expected_gd15'])} ({pick['gd15_n']}) · {pick.get('reason','—')}",
                    no_wrap=True,overflow='ellipsis'))
        elif wildcard['reason']!='not_applicable':
            parts.append(Text(f"Wildcard: brak opcji spełniających warunek (+{100*wildcard['min_p_win_gain']:.1f} pp / mała pula).",style='dim'))
        return Panel(Group(*parts), title='2 · Ranking i Wildcard', border_style='green')

    def _predictions(self):
        if not self.report['active']:
            return Panel('Oczekiwanie na draft.', title='3 · Otwarte role i flex', border_style='blue')
        table = Table(box=box.SIMPLE, expand=True, padding=(0,1))
        table.add_column('Slot', no_wrap=True)
        for title in ('Top 1','Top 2','Top 3'):
            table.add_column(title)
        for row in self.report['recommendations']:
            if row['locked']:
                continue
            label = ('A' if row['team']==0 else 'E')+' '+ROLE_SHORT[row['role']]
            entries=[]
            for pick in row['top_picks'][:3]:
                name=self.name(pick['champion_id'])
                if getattr(self,'compact',False):
                    name=name if len(name)<=6 else name[:5]+'…'
                    p='—' if pick['p_win'] is None else f"{pick['p_win']:.0%}"
                    entries.append(Text(f"{name} {p} ({pick['training_n']})"))
                else:
                    entries.append(Text(f"{name} {probability(pick['p_win'])}\nn={pick['training_n']} · PR {pick['role_pick_rate']:.1%}"))
            table.add_row(label, *(entries+[Text('—')]*(3-len(entries))))
        flex = Text('Flex przeciwnika · wspólne przypisanie ról\n', style='bold blue')
        count = 0
        for player, probabilities in zip(self.snapshot.state.their_team,self.report['enemy_role_probabilities']):
            if not player.is_locked:
                continue
            count += 1
            top = sorted(zip(Role,probabilities),key=lambda item:-item[1])[:2]
            description = ' / '.join(f'{ROLE_SHORT[r.value]} {p:.0%}' for r,p in top if p>=.01)
            flex.append(f'{self.name(player.champion_id)}: {description}\n', style='')
        if not count:
            flex.append('Brak locków przeciwnika.', style='dim')
        scope='/'.join(self.report.get('popularity_scope',[]))
        legend='A/E: sojusznik/wróg. n = wszystkie regiony; PR = '+scope if scope else 'A/E: sojusznik/wróg. P(win) jego zespołu; (n) = gry na roli.'
        return Panel(Group(table, Text(legend,style='dim'), flex),
                     title='3 · Top 3 otwartych ról i flex', border_style='blue')

    def _influence(self):
        if not self.report['active']:
            return Panel('Oczekiwanie na draft.', title='4 · Wpływ 10 graczy', border_style='magenta')
        state = self.snapshot.state
        table = Table(box=box.SIMPLE, expand=True, padding=(0,1))
        for title in ('Slot','Champion','φ','Δ pp','Regret','Pierwotny lock'):
            table.add_column(title, no_wrap=title in ('φ','Δ pp','Regret'))
        players = {p.cell_id:p for p in state.my_team+state.their_team}
        events = {p['actor_cell_id']:p for p in self.report['pick_events']}
        for row, phi in zip(self.report['recommendations'],self.report['attribution']['values']):
            player = players.get(row['cell_id'])
            event = events.get(row['cell_id'],{})
            champion = self.name(player.champion_id) if player and player.is_locked else '—'
            slot = ('A' if row['team']==0 else 'E')+' '+ROLE_SHORT[row['role']]
            if player and player.is_local_player:
                slot += ' •'
            table.add_row(slot, Text(champion), Text(signed(phi),style='green' if phi>=0 else 'red'),
                          signed(event.get('marginal_shift'),scale=100,digits=1), signed(event.get('pick_regret')),
                          Text(self.name(event.get('champion_id',0))))
        total = self.report['attribution']
        explanation = Text('φ: logit bieżącego składu. Δ: pp przy locku. Regret: utility przy locku.\n'
                           'Swapy nie przepisują pierwotnych decyzji; — oznacza brak obserwacji.\n',style='dim')
        explanation.append(f"Σφ + baseline = {sum(total['values'])+total['baseline']:+.4f} · "
                           f"baseline {total['baseline']:+.4f}",style='dim')
        if self.report.get('ml_delta_logit'):
            explanation.append(f"\nML osobno: {self.report['ml_delta_logit']:+.4f}; logit końcowy {self.report['logit']:+.4f}",style='dim')
        return Panel(Group(table,explanation),title='4 · Wpływ 10 graczy',border_style='magenta')

    def render(self, width: int, height: int):
        self.compact=width<150 or height<48
        panels = [self._status(),self._ranking(),self._predictions(),self._influence()]
        if width < 132 or height < 42:
            # Natural-height stacked view for small terminals / redirected output.
            return Group(Text('Pełny układ 2×2: terminal co najmniej 132×42.',style='dim'),*panels)
        # Natural row heights: neither a long champion name nor Wildcard may be
        # silently clipped by a fixed-height sub-layout.
        grid = Table.grid(expand=True,padding=(0,1))
        grid.add_column(ratio=1);grid.add_column(ratio=1)
        grid.add_row(panels[0],panels[1]);grid.add_row(panels[2],panels[3])
        return grid


async def run_dashboard(config: AppConfig, artifact_dir: Path, *, replay_path: Path | None = None,
                        role: str | None = None, interval: float = 1., once=False,
                        console: Console | None = None, simulator=None, snapshots=None):
    if not isfinite(interval) or interval < 0 or interval > 60:
        raise ValueError('Replay interval must be between 0 and 60 seconds')
    if role is not None and replay_path is None:
        raise ValueError('--role is available only with --replay')
    console = console or Console()
    simulator = simulator or bootstrap(artifact_dir)
    names = json.loads((ARTIFACTS_DIR/'champion_map.json').read_text(encoding='utf-8'))['id_to_name']
    dashboard = Dashboard(simulator,names,replay_mode=replay_path is not None,role=role)
    # No refresh timer, animations, or clock ticks. Only consume() can request a redraw.
    with Live(console=console,auto_refresh=False,vertical_overflow='ellipsis') as live:
        def show(snapshot):
            changed = dashboard.consume(snapshot)
            if changed:
                live.update(dashboard.render(console.width,console.height),refresh=True)
            return changed

        if replay_path is not None:
            for snapshot in replay(replay_path):
                if show(snapshot):
                    if once:
                        break
                    if interval:
                        await asyncio.sleep(interval)
        elif snapshots is not None:  # Injectable live stream for offline reconnect/cancellation tests.
            async for snapshot in snapshots:
                show(snapshot)
                if once:
                    break
        else:
            async with LcuConnector(config) as connector:
                if once:
                    show(await connector.poll())
                else:
                    async for snapshot in connector.watch():
                        show(snapshot)
    return dashboard

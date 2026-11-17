"""Descriptive local Riot-only report; no sampling, time-decay or model scores."""
import json
from pathlib import Path

import polars as pl


def history_report(private_dir: Path, champion_map: Path, minimum_games: int = 3) -> str:
    names = json.loads(champion_map.read_text())['id_to_name']
    games = pl.read_parquet(private_dir / 'my_games.parquet')
    timeline = pl.read_parquet(private_dir / 'my_timeline_features.parquet')
    data = games.join(timeline.select('match_id','puuid','cs_15','gd_15'),on=['match_id','puuid'],how='left',validate='1:1')
    metrics = [pl.len().alias('N'),(pl.col('win').mean()*100).alias('WR'),
               pl.col('cs_15').mean(),pl.col('gd_15').mean(),pl.col('gd_15').count().alias('N15')]
    def table(rows, champion=False):
        result=['| Champion / role | N | WR | CS@15 | GD@15 | N@15 |' if champion else '| Role | N | WR | CS@15 | GD@15 | N@15 |',
                '|---|---:|---:|---:|---:|---:|']
        for r in rows:
            label=r['role']
            if champion: label=names.get(str(r['champion_id']),str(r['champion_id']))+' / '+label
            cs='—' if r['cs_15'] is None else f"{r['cs_15']:.1f}"
            gd='—' if r['gd_15'] is None else f"{r['gd_15']:+.0f}"
            result.append(f"| {label} | {r['N']} | {r['WR']:.1f}% | {cs} | {gd} | {r['N15']} |")
        return '\n'.join(result)
    total=data.select(metrics).row(0,named=True)
    return (f"Riot-only local history: {total['N']} games, {total['WR']:.1f}% WR; {total['N15']} GD@15 observations.\n\n"
        +table(data.group_by('role').agg(metrics).sort('N',descending=True).to_dicts())+'\n\n'
        +table(data.group_by('champion_id','role').agg(metrics).filter(pl.col('N')>=minimum_games).sort('N',descending=True).to_dicts(),True)
        +'\n\nWR uses all games; @15 means exclude nulls. Off-role samples are small.\n')

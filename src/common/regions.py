"""Canonical MATCH-V5 routing derived from the match ID, never the seed account."""
import polars as pl

PLATFORMS = {'eun1':'europe','euw1':'europe','tr1':'europe','ru':'europe',
             'na1':'americas','br1':'americas','la1':'americas','la2':'americas',
             'kr':'asia','jp1':'asia','oc1':'sea','ph2':'sea','sg2':'sea','th2':'sea','tw2':'sea','vn2':'sea'}
EU_PLATFORMS = ('eun1', 'euw1')


def match_platform(match_id):
    platform = match_id.split('_', 1)[0].lower()
    if platform not in PLATFORMS:
        raise ValueError('Unknown match platform')
    return platform


def with_regions(frame):
    """Also upgrades legacy frames lazily; match prefixes are authoritative."""
    return frame.with_columns(pl.col('match_id').str.split('_').list.first().str.to_lowercase().alias('platform')).with_columns(
        pl.col('platform').replace_strict(PLATFORMS, default='unknown').alias('region'))

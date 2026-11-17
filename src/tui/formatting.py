"""Shared plain-text formatting for diagnostic CLI and Rich dashboard."""
from math import isfinite


def gold(value):
    if value is None or not isfinite(value):
        return '—'
    rounded=round(value)
    return f'{rounded:+d}g' if rounded else '0g'


def probability(value):
    return '—' if value is None else f'{value:.1%}'


def signed(value, *, scale=1., suffix='', digits=3):
    return '—' if value is None else f'{value*scale:+.{digits}f}{suffix}'

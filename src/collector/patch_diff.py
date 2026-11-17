"""Patch discount heuristics: detailed Data Dragon diff plus reviewed patch notes.

Data Dragon omits some ability ratios and mechanics. A high gamma means no change
was detected, not proof of unchanged gameplay. Overrides are scoped to exact build
pairs so a later hotfix cannot silently inherit a prior review.
"""
from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, PositiveInt

from src.common.config import CONFIG_DIR
from src.collector.ddragon import fetch_versions, fetch_champion_data, numeric_versions, validate_champion_data, version_key

Gamma = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class Override(BaseModel):
    model_config = ConfigDict(extra='forbid')
    gamma: Gamma
    reason: str = Field(min_length=1)


class PatchReview(BaseModel):
    model_config = ConfigDict(extra='forbid')
    current_version: str
    previous_version: str
    source_url: HttpUrl
    champions: dict[PositiveInt, Override]


class OverrideFile(BaseModel):
    model_config = ConfigDict(extra='forbid')
    schema_version: Literal[1]
    reviews: list[PatchReview]


class PatchDiffReport(BaseModel):
    schema_version: Literal[1] = 1
    current_version: str
    previous_version: str
    coverage: Literal['reviewed_direct_champion_changes', 'data_dragon_only']
    sources: list[str]
    gamma_by_champion: dict[int, Gamma]
    changes: dict[int, list[str]]


def resolve_patch_versions(
    v_curr: str | None = None, v_prev: str | None = None,
    *, versions: list[str] | None = None,
) -> tuple[str, str]:
    """Select the newest build of the preceding distinct major/minor patch.

    Explicit pairs do not need the versions endpoint. Sort numerically, including
    season rollover and double-digit patches/builds; reject same-patch comparisons.
    """
    if v_curr is not None:
        version_key(v_curr)
    if v_prev is not None:
        version_key(v_prev)
    if v_curr is None or v_prev is None:
        available = fetch_versions() if versions is None else versions
        ordered = sorted(set(numeric_versions(available)), key=version_key, reverse=True)
        if not ordered:
            raise ValueError('No Data Dragon versions available')
        if v_curr is None:
            v_curr = ordered[0]
        if v_prev is None:
            v_prev = next((v for v in ordered if version_key(v)[:2] < version_key(v_curr)[:2]), None)
            if v_prev is None:
                raise ValueError(f'No previous distinct patch available before {v_curr}')
    if version_key(v_prev)[:2] >= version_key(v_curr)[:2]:
        raise ValueError('Previous version must belong to an older distinct patch')
    return v_curr, v_prev


def _spell_signature(champion: dict[str, Any]) -> list[dict[str, Any]]:
    # Exclude artwork and level-up UI metadata, which can change without balance changes.
    return [{k: v for k, v in spell.items() if k not in {'image', 'leveltip'}} for spell in champion['spells']]


def compare_champion_data(
    current: dict[str, Any], previous: dict[str, Any],
    *, default_untouched_gamma: float = 0.90, changed_gamma: float = 0.25,
) -> tuple[dict[int, float], dict[int, list[str]]]:
    """Pure comparison; new champions receive no previous-patch weight."""
    if not (
        math.isfinite(changed_gamma) and math.isfinite(default_untouched_gamma)
        and 0 <= changed_gamma < default_untouched_gamma <= 1
    ):
        raise ValueError('Require 0 <= changed_gamma < default_untouched_gamma <= 1')
    validate_champion_data(current, full=True)
    validate_champion_data(previous, full=True)
    old_by_id = {int(c['key']): c for c in previous['data'].values()}
    gammas, changes = {}, {}
    for champion in current['data'].values():
        cid = int(champion['key'])
        old = old_by_id.get(cid)
        reasons = []
        if old is None:
            gammas[cid], changes[cid] = 0.0, ['new_champion']
            continue
        if champion['stats'] != old['stats']:
            reasons.append('base_stats')
        if _spell_signature(champion) != _spell_signature(old):
            reasons.append('abilities')
        if {k: v for k, v in champion['passive'].items() if k != 'image'} != {
            k: v for k, v in old['passive'].items() if k != 'image'
        }:
            reasons.append('passive')
        gammas[cid] = changed_gamma if reasons else default_untouched_gamma
        if reasons:
            changes[cid] = reasons
    return gammas, changes


def build_patch_report(
    v_curr: str | None = None, v_prev: str | None = None,
    default_untouched_gamma: float = 0.90, changed_gamma: float = 0.25,
    *, overrides_path: Path | None = None,
) -> PatchDiffReport:
    v_curr, v_prev = resolve_patch_versions(v_curr, v_prev)
    current = fetch_champion_data(v_curr, full=True)
    previous = fetch_champion_data(v_prev, full=True)
    gammas, changes = compare_champion_data(
        current, previous, default_untouched_gamma=default_untouched_gamma, changed_gamma=changed_gamma,
    )
    path = overrides_path if overrides_path is not None else CONFIG_DIR / 'patch_overrides.json'
    overrides = OverrideFile.model_validate_json(path.read_text(encoding='utf-8'))
    matches = [r for r in overrides.reviews if (r.current_version, r.previous_version) == (v_curr, v_prev)]
    if len(matches) > 1:
        raise ValueError(f'Duplicate patch reviews for {v_prev} -> {v_curr}')
    sources = [f'https://ddragon.leagueoflegends.com/cdn/{v}/data/en_US/championFull.json' for v in (v_prev, v_curr)]
    if matches:
        review = matches[0]
        for cid, override in review.champions.items():
            if cid not in gammas:
                raise ValueError(f'Patch override refers to unknown champion ID {cid}')
            gammas[cid] = min(gammas[cid], changed_gamma, override.gamma)
            changes.setdefault(cid, []).append(f'patch_notes: {override.reason}')
        sources.append(str(review.source_url))
    else:
        warnings.warn(
            f'No patch-note review for {v_prev} -> {v_curr}; Data Dragon can miss ability changes. '
            'Add a review to config/patch_overrides.json before trusting unchanged classifications.',
            UserWarning, stacklevel=2,
        )
    return PatchDiffReport(
        current_version=v_curr, previous_version=v_prev,
        coverage='reviewed_direct_champion_changes' if matches else 'data_dragon_only',
        sources=sources, gamma_by_champion=gammas, changes=changes,
    )


def compute_patch_diff(
    v_curr: str | None = None, v_prev: str | None = None,
    default_untouched_gamma: float = 0.90, changed_gamma: float = 0.25,
    *, overrides_path: Path | None = None,
) -> dict[int, float]:
    """Return Riot champion IDs mapped to discount factors (compatibility API)."""
    return build_patch_report(
        v_curr, v_prev, default_untouched_gamma, changed_gamma, overrides_path=overrides_path,
    ).gamma_by_champion

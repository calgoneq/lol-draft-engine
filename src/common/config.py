from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Literal
from datetime import datetime

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / 'config'
DATA_DIR = PROJECT_ROOT / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
ARTIFACTS_DIR = DATA_DIR / 'artifacts'


class SettingsModel(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False, hide_input_in_errors=True)


class LeagueSettings(SettingsModel):
    platform: str = Field(default='euw1', min_length=1)
    routing: Literal['europe', 'americas', 'asia', 'sea'] = 'europe'
    macos_path: str = Field(default='/Applications/League of Legends.app/Contents/LoL', min_length=1)
    windows_path: str = Field(default='C:/Riot Games/League of Legends', min_length=1)
    client_path: Path | None = None  # LOL_PATH overrides automatic platform paths.


class LcuSettings(SettingsModel):
    poll_interval_ms: int = Field(default=500, gt=0)
    request_timeout_s: float = Field(default=2.0, gt=0)
    ca_bundle: Path | None = None


class EngineSettings(SettingsModel):
    dodge_warning_wr_threshold: float = Field(default=0.38, ge=0, le=1)
    lambda_risk: float = Field(default=0.35, ge=0)
    pair_shrinkage_constant: float = Field(default=200.0, gt=0)
    personal_history_half_life_days: float = Field(default=45.0, gt=0)
    personal_tau_champion: float = Field(default=50., gt=0)
    personal_tau_matchup: float = Field(default=80., gt=0)
    personal_reset_before_ms: dict[int, int] = Field(default_factory=dict)
    personal_patch_weights: dict[str, float] = Field(default_factory=dict)
    cvar_alpha: float = Field(default=.15, gt=0, le=1)
    response_temperature: float = Field(default=5., ge=0)
    comfort_utility_weight: float = Field(default=.02, ge=0)
    early_preference_weight: float = Field(default=0., ge=0)
    early_gold_scale: float = Field(default=1000., gt=0)
    otp_utility_weight: float = Field(default=0., ge=0)
    spike_trap_weight: float = Field(default=0., ge=0)
    fallback_max_difficulty: float = Field(default=5., ge=0, le=10)
    fallback_min_games: int = Field(default=50, ge=1)
    fallback_min_master_games: int = Field(default=10, ge=1)
    fallback_max_otp_skew: float = Field(default=.08, ge=0, le=1)
    fallback_otp_min_group: int = Field(default=10, ge=1)
    fallback_difficulty_weight: float = Field(default=.04, ge=0)
    recency_min_games: int = Field(default=5, ge=1)
    recency_window_days: int = Field(default=90, ge=1)
    recency_pinned_comfort_factor: float = Field(default=.8, gt=0, le=1)
    side_prior_matches: float = Field(default=20000., ge=0)
    gd15_prior_observations: float = Field(default=20., ge=0)
    wildcard_enabled: bool = True
    wildcard_min_p_win_gain: float = Field(default=.03, ge=0, le=1)
    wildcard_min_pool_options: int = Field(default=2, ge=1, le=3)
    wildcard_max_options: int = Field(default=2, ge=1, le=2)
    wildcard_depleted_options: int = Field(default=5, ge=1, le=5)
    base_prior_mass: float = Field(default=100., gt=0)
    diamond_prior_cap: float = Field(default=50., ge=0)
    global_min_role_games: int = Field(default=20, ge=1)
    global_confidence_weight: float = Field(default=.35, ge=0)
    ban_opportunity_weight: float = Field(default=1., ge=0)
    ban_pool_synergy_weight: float = Field(default=1., ge=0)
    ban_blue_access: float = Field(default=.65, ge=0, le=1)
    ban_red_access: float = Field(default=.5, ge=0, le=1)
    dodge_enabled: bool = False


class MLSettings(SettingsModel):
    enabled: bool = False
    max_candidates: int = Field(default=15, ge=1, le=15)
    logistic_c: float = Field(default=1., gt=0)
    residual_estimators: int = Field(default=60, ge=1, le=200)
    min_logloss_gain: float = Field(default=.001, ge=0)
    min_brier_gain: float = Field(default=.0005, ge=0)
    max_ece: float = Field(default=.05, gt=0)
    region_weight_eu: float = Field(default=1., gt=0)
    region_weight_na: float = Field(default=.6, gt=0)
    region_weight_asia: float = Field(default=.35, gt=0)
    region_weight_other: float = Field(default=.25, gt=0)
    min_dodge_tail_games: int = Field(default=100, ge=30)


class CollectorSettings(SettingsModel):
    timeline_subsample_size: int = Field(default=15000, gt=0)
    queue_id: int = Field(default=420, gt=0)
    max_history_days: int = Field(default=90, gt=0)
    max_matches: int = Field(default=500, gt=0, le=500)
    history_reset_at: datetime | None = None
    timeline_tolerance_ms: int = Field(default=5000, ge=0, le=30000)
    request_timeout_s: float = Field(default=20, gt=0)
    max_retries: int = Field(default=3, ge=0, le=10)
    rate_limit_utilization: float = Field(default=0.9, gt=0, le=1)


class AppConfig(SettingsModel):
    riot_api_key: SecretStr | None = None
    league: LeagueSettings = Field(default_factory=LeagueSettings)
    lcu: LcuSettings = Field(default_factory=LcuSettings)
    engine: EngineSettings = Field(default_factory=EngineSettings)
    collector: CollectorSettings = Field(default_factory=CollectorSettings)
    ml: MLSettings = Field(default_factory=MLSettings)


def load_config(settings_path: Path | None = None, *, env_path: Path | None = None) -> AppConfig:
    """Load TOML, then project .env, then process overrides without mutating os.environ.

    Missing settings files are errors. A missing .env is fine: public Data Dragon
    metadata does not require a Riot API key.
    """
    settings_path = settings_path if settings_path is not None else CONFIG_DIR / 'settings.toml'
    env_path = env_path if env_path is not None else PROJECT_ROOT / '.env'
    with settings_path.open('rb') as f:
        data = tomllib.load(f)
    env = {**dotenv_values(env_path), **os.environ}
    if 'RIOT_API_KEY' in env:
        data['riot_api_key'] = env['RIOT_API_KEY'] or None
    for env_name, field in (
        ('RIOT_PLATFORM', 'platform'),
        ('RIOT_ROUTING', 'routing'),
        ('LOL_PATH', 'client_path'),
    ):
        if env.get(env_name):
            data.setdefault('league', {})[field] = env[env_name]
    return AppConfig.model_validate(data)

"""Validated, editable Phase 0 metadata; unknown range stays unknown."""

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from src.common.config import CONFIG_DIR, SettingsModel
from src.common.types import Role


class PoolEntry(SettingsModel):
    champion_id: int = Field(gt=0)
    role: Role
    comfort_weight: float = Field(ge=0, le=1)
    notes: str = ""
    enabled: bool = True
    pinned: bool = False


class PlayerPool(SettingsModel):
    game_name: str = Field(min_length=1)
    tag_line: str = Field(min_length=1)
    puuid: str | None = None
    pool: list[PoolEntry]
    primary_role: Role | None = None
    allowed_roles: list[Role] = Field(default_factory=lambda: list(Role))
    off_role_mode: Literal['configured_pool','safe_meta'] = 'configured_pool'

    @model_validator(mode="after")
    def unique_entries(self) -> "PlayerPool":
        keys = [(entry.champion_id, entry.role) for entry in self.pool]
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate champion/role entries in player pool")
        if len(self.allowed_roles) != len(set(self.allowed_roles)):
            raise ValueError('Duplicate allowed roles')
        if self.primary_role is not None and self.primary_role not in self.allowed_roles:
            raise ValueError('Primary role must be allowed')
        if any(p.enabled and p.role not in self.allowed_roles for p in self.pool):
            raise ValueError('Enabled pool entry has a disallowed role')
        return self


class ChampionTraits(SettingsModel):
    engage: float = Field(ge=0, le=1)
    disengage: float = Field(ge=0, le=1)
    waveclear: float = Field(ge=0, le=1)
    range_type: Literal["MELEE", "RANGED"] | None = None


class TraitsConfig(SettingsModel):
    comment: str = Field(alias="_comment")
    default: ChampionTraits = Field(alias="_default")
    traits: dict[str, ChampionTraits]

    def for_champion(self, key: str) -> ChampionTraits:
        """Use exact Data Dragon keys (e.g. AurelionSol), then conservative defaults."""
        return self.traits.get(key, self.default).model_copy(deep=True)


def load_player_pool(path: Path | None = None) -> PlayerPool:
    path = path if path is not None else CONFIG_DIR / "my_pool.json"
    return PlayerPool.model_validate_json(path.read_text(encoding="utf-8"))


def load_champion_traits(path: Path | None = None) -> TraitsConfig:
    path = path if path is not None else CONFIG_DIR / "champion_traits.json"
    return TraitsConfig.model_validate_json(path.read_text(encoding="utf-8"))

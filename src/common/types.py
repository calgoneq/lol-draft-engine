from __future__ import annotations

from enum import Enum
from typing import Optional, List, Literal
from pydantic import BaseModel, Field


class Role(str, Enum):
    TOP = "TOP"
    JUNGLE = "JUNGLE"
    MIDDLE = "MIDDLE"
    BOTTOM = "BOTTOM"
    UTILITY = "UTILITY"

    @classmethod
    def from_lcu(cls, pos: Optional[str]) -> Optional[Role]:
        """Maps LCU position string to canonical Role enum.
        LCU uses 'top', 'jungle', 'middle', 'bottom', 'utility'.
        Empty string (e.g. in Custom Draft or theirTeam) maps to None.
        """
        if not pos:
            return None
        cleaned = pos.strip().upper()
        if not cleaned:
            return None
        # Handle variations if any (e.g., 'MID' -> 'MIDDLE', 'BOT' -> 'BOTTOM', 'SUPPORT' -> 'UTILITY')
        aliases = {
            "MID": "MIDDLE",
            "BOT": "BOTTOM",
            "ADC": "BOTTOM",
            "SUP": "UTILITY",
            "SUPPORT": "UTILITY",
        }
        val = aliases.get(cleaned, cleaned)
        try:
            return cls(val)
        except ValueError:
            return None


class TeamSide(str, Enum):
    BLUE = "BLUE"
    RED = "RED"


class PlayerSlot(BaseModel):
    cell_id: int
    champion_id: int = 0
    assigned_position: Optional[Role] = None
    spell1_id: int = 0
    spell2_id: int = 0
    is_local_player: bool = False
    is_locked: bool = False
    hover_champion_id: int = 0
    pick_order: int | None = None
    display_name: str = ""


class DraftAction(BaseModel):
    id: int
    actor_cell_id: int
    champion_id: int
    type: Literal["ban", "pick"]
    is_ally_action: bool | None = None
    is_in_progress: bool = False
    completed: bool = False
    order: int = 0


class SwapRequest(BaseModel):
    id: int
    cell_id: int = -1
    state: str = "UNKNOWN"


class PickRecord(BaseModel):
    """First observed lock; order is the simultaneous action group, not a timestamp."""
    action_id: int
    actor_cell_id: int
    champion_id: int
    order: int
    is_ally_action: bool | None = None


class DraftState(BaseModel):
    is_in_champ_select: bool = False
    my_side: TeamSide | None = None
    side_source: str = "unknown"
    game_id: int = 0
    queue_id: int | None = None
    local_player_cell_id: int = -1
    local_role: Optional[Role] = None
    
    my_team: List[PlayerSlot] = Field(default_factory=list)
    their_team: List[PlayerSlot] = Field(default_factory=list)
    
    my_bans: List[int] = Field(default_factory=list)
    their_bans: List[int] = Field(default_factory=list)
    
    actions: List[List[DraftAction]] = Field(default_factory=list)
    pick_order_swaps: list[SwapRequest] = Field(default_factory=list)
    trades: list[SwapRequest] = Field(default_factory=list)
    pick_history: list[PickRecord] = Field(default_factory=list)
    history_complete: bool = False
    warnings: list[str] = Field(default_factory=list)
    phase: str = "WAITING"  # "PLANNING", "BAN_PICK", "FINALIZATION", etc.
    
    # State tracking
    counter: int = 0
    last_update_hash: str = ""


    @property
    def bans_open(self) -> bool:
        if self.phase not in ('PLANNING', 'BAN_PICK'):
            return False
        if self.phase == 'PLANNING':
            return not any(p.is_locked for p in self.my_team+self.their_team)
        bans=[a for group in self.actions for a in group if a.type=='ban']
        # Completion includes skipped bans (champion_id=0); never infer from ban count.
        if bans:
            return any(not a.completed for a in bans)
        return False  # No evidence of pending bans in custom/pick-only drafts.

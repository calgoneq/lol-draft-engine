"""Joint role assignment, never using enemy spells or hidden assignedPosition."""
from dataclasses import dataclass
from itertools import permutations

import numpy as np

from src.common.types import Role

ROLES = tuple(Role)
PERMUTATIONS = np.array(list(permutations(range(5))),dtype=np.int8)


@dataclass(frozen=True)
class FlexResult:
    assignments: np.ndarray
    probabilities: np.ndarray
    marginals: np.ndarray
    map_roles: np.ndarray
    prior_fallback: bool = False


def solve_flex(champion_ids, role_probabilities, *, cell_ids=None, locked_enemy_roles: dict[int, Role] | None = None) -> FlexResult:
    k=len(champion_ids)
    if not 0 <= k <= 5: raise ValueError('At most five enemy slots are supported')
    cells=list(range(k)) if cell_ids is None else list(cell_ids)
    if len(cells)!=k or len(set(cells))!=k: raise ValueError('Cell IDs must be unique')
    priors=np.asarray(role_probabilities,dtype=float).reshape(k,5)
    if not np.isfinite(priors).all() or (priors<0).any(): raise ValueError('Invalid role priors')
    assignments=np.unique(PERMUTATIONS[:,:k],axis=0)
    constraints=locked_enemy_roles or {}
    for cell,role in constraints.items():
        if cell not in cells: raise ValueError('Override refers to an unknown cell')
        assignments=assignments[assignments[:,cells.index(cell)]==ROLES.index(Role(role))]
    if not len(assignments): raise ValueError('Role overrides conflict: roles must be unique')
    weights=np.prod(priors[np.arange(k),assignments],axis=1)
    fallback=not weights.sum()>0
    if fallback: weights=np.ones(len(assignments))
    weights/=weights.sum()
    marginal=np.zeros((k,5))
    for i in range(k): np.add.at(marginal[i],assignments[:,i],weights)
    return FlexResult(assignments,weights,marginal,assignments[np.argmax(weights)],fallback)

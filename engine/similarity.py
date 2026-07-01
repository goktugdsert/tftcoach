"""
Similarity scoring (Stage 2: Dynamic Intersection).

Each champion recorded in Shop Momentum increments the score of every comp it
belongs to, weighted by its role in that comp (carry > core > early). The result
is a ranking of how well the observed shop stream matches each S-Tier comp.
"""

from __future__ import annotations

from dataclasses import dataclass

from engine.comps import Comp
from engine.momentum import ShopMomentum


@dataclass
class CompScore:
    comp: Comp
    score: float

    @property
    def id(self) -> str:
        return self.comp.id


def score_comp(comp: Comp, momentum: ShopMomentum) -> float:
    """Sum of (drop frequency x role weight) over the comp's units."""
    total = 0.0
    for unit in comp.all_units():
        freq = momentum.frequency(unit)
        if freq:
            total += freq * comp.role_weight(unit)
    return total


def rank_comps(
    comps: list[Comp],
    momentum: ShopMomentum,
    excluded: set[str] | None = None,
) -> list[CompScore]:
    """Rank comps by similarity score, descending. `excluded` = comp ids to drop.

    Ties break by higher win_rate, then comp id, so ordering is deterministic.
    """
    excluded = excluded or set()
    scored = [
        CompScore(c, score_comp(c, momentum))
        for c in comps
        if c.id not in excluded
    ]
    scored.sort(key=lambda cs: (-cs.score, -cs.comp.win_rate, cs.comp.id))
    return scored

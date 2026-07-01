"""
Macro-archetype elimination (Stage 3: Soft Commit).

Aggregates Shop Momentum evidence per archetype (AD / AP / tank / ...). An
archetype whose evidence is negligible relative to the strongest one is
eliminated, which in turn eliminates all comps of that archetype. This is the
"Zero AD champions dropped -> Eliminate all AD flex comps" rule.
"""

from __future__ import annotations

from collections import defaultdict

from config import ARCHETYPE_ELIMINATE_RATIO
from engine.comps import Comp
from engine.momentum import ShopMomentum


def archetype_evidence(comps: list[Comp], momentum: ShopMomentum) -> dict[str, float]:
    """Total weighted momentum evidence per archetype.

    A champion contributes to an archetype via its strongest role across all
    comps of that archetype (so shared early units don't over-count).
    """
    # Seed every archetype at 0 so a completely starved archetype (no drops at
    # all) is still present and therefore eliminable, not silently ignored.
    evidence: dict[str, float] = {c.archetype: 0.0 for c in comps}
    # Map archetype -> {champ: best role weight seen in that archetype's comps}
    best_weight: dict[str, dict[str, int]] = defaultdict(dict)
    for comp in comps:
        for unit in comp.all_units():
            w = comp.role_weight(unit)
            cur = best_weight[comp.archetype].get(unit, 0)
            if w > cur:
                best_weight[comp.archetype][unit] = w

    for arch, units in best_weight.items():
        for unit, weight in units.items():
            freq = momentum.frequency(unit)
            if freq:
                evidence[arch] += freq * weight
    return dict(evidence)


def eliminated_archetypes(evidence: dict[str, float]) -> set[str]:
    """Archetypes whose evidence is below ARCHETYPE_ELIMINATE_RATIO * the max.

    Never eliminates the strongest archetype. If nothing has evidence yet,
    eliminates nothing (still in the dark -> stay open).
    """
    if not evidence:
        return set()
    top = max(evidence.values())
    if top <= 0:
        return set()
    threshold = top * ARCHETYPE_ELIMINATE_RATIO
    return {arch for arch, ev in evidence.items() if ev < threshold}

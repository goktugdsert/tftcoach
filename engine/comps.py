"""
Comp data model + loader for the meta_comps.json contract.

This is the ONLY thing the live engine reads (Module 1 writes the file offline).
Keeping the loader here decouples Module 3 from the offline pipeline: as long as
the JSON matches this shape, the engine doesn't care how it was produced.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from config import META_COMPS_PATH, ROLE_WEIGHT_CARRY, ROLE_WEIGHT_CORE, ROLE_WEIGHT_EARLY


@dataclass(frozen=True)
class Comp:
    id: str
    name: str
    tier: str
    win_rate: float
    archetype: str                       # "AD" | "AP" | "tank" | ...
    carries: tuple[str, ...] = ()        # item carriers (define the comp)
    core: tuple[str, ...] = ()           # core board units
    early: tuple[str, ...] = ()          # early holders / transition units

    def all_units(self) -> set[str]:
        return set(self.carries) | set(self.core) | set(self.early)

    def role_weight(self, champ: str) -> int:
        """Weight of seeing `champ` as evidence for this comp (0 if unrelated)."""
        if champ in self.carries:
            return ROLE_WEIGHT_CARRY
        if champ in self.core:
            return ROLE_WEIGHT_CORE
        if champ in self.early:
            return ROLE_WEIGHT_EARLY
        return 0


def load_comps(path: Path = META_COMPS_PATH) -> list[Comp]:
    if not path.exists():
        raise FileNotFoundError(
            f"meta_comps.json not found at {path}. "
            "Module 1 (merge_contract.py) produces it; a sample ships in data/."
        )
    raw = json.loads(path.read_text(encoding="utf-8"))
    comps: list[Comp] = []
    for c in raw.get("comps", []):
        comps.append(
            Comp(
                id=c["id"],
                name=c["name"],
                tier=c.get("tier", "?"),
                win_rate=float(c.get("win_rate", 0.0)),
                archetype=c.get("archetype", "unknown"),
                carries=tuple(c.get("carries", [])),
                core=tuple(c.get("core", [])),
                early=tuple(c.get("early", [])),
            )
        )
    if not comps:
        raise ValueError(f"No comps found in {path}")
    return comps

"""
Match statistics: a per-champion appearance tally for the whole game.

Counts how many times each champion has appeared in the shop, incremented ONLY on
true rerolls (the 2/5-rule signal), so sitting on a shop never inflates the count.
This is the reporting surface -- distinct from the decision engine's ShopMomentum
(which exists to score comps). MatchStats adds cost breakdowns, a summary, and
JSON persistence for post-game review.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from config import CHAMPION_DIR, CURRENT_SET


def load_cost_lookup() -> dict[str, int]:
    """champion key -> cost, from the champions.json manifest (empty if absent)."""
    path = CHAMPION_DIR / CURRENT_SET / "champions.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: v.get("cost") for k, v in data.items() if v.get("cost") is not None}


class MatchStats:
    def __init__(self, cost_lookup: dict[str, int] | None = None):
        self._counts: Counter[str] = Counter()
        self.total_rerolls = 0
        self._cost = cost_lookup if cost_lookup is not None else load_cost_lookup()

    # ------------------------------------------------------------------ #
    def record_reroll(self, shop: list[str | None]) -> None:
        """Tally each champion in one true-reroll shop (None slots ignored)."""
        self.total_rerolls += 1
        for name in shop:
            if name:
                self._counts[name] += 1

    # ---- queries ------------------------------------------------------ #
    def count(self, champ: str) -> int:
        return self._counts[champ]

    def counts(self) -> dict[str, int]:
        return dict(self._counts)

    def total_appearances(self) -> int:
        return sum(self._counts.values())

    def unique_champions(self) -> int:
        return len(self._counts)

    def most_common(self, n: int | None = None) -> list[tuple[str, int]]:
        return self._counts.most_common(n)

    def by_cost(self) -> dict[int, int]:
        """Total appearances grouped by champion cost tier."""
        out: Counter[int] = Counter()
        for champ, c in self._counts.items():
            cost = self._cost.get(champ)
            if cost is not None:
                out[cost] += c
        return dict(sorted(out.items()))

    # ---- reporting / persistence -------------------------------------- #
    def summary(self) -> dict:
        return {
            "total_rerolls": self.total_rerolls,
            "total_appearances": self.total_appearances(),
            "unique_champions": self.unique_champions(),
            "by_cost": self.by_cost(),
            "most_seen": self.most_common(5),
        }

    def to_dict(self) -> dict:
        """Full serializable record: per-champion counts (with cost) + summary."""
        champions = {
            champ: {"count": c, "cost": self._cost.get(champ)}
            for champ, c in self._counts.most_common()
        }
        return {"summary": self.summary(), "champions": champions}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    def reset(self) -> None:
        self._counts.clear()
        self.total_rerolls = 0

"""
Shop Momentum: the AI's sole memory. A frequency count of which champions have
dropped across true rerolls. This is the stateless, shop-driven source of truth
from the project philosophy -- no board, no bench, no synergy panel.

Only True Rerolls (per Module 2's 2/5 rule) should be recorded, so a player
scouting or slow-rolling on a single unit doesn't distort the signal.
"""

from __future__ import annotations

from collections import Counter


class ShopMomentum:
    def __init__(self):
        self._counts: Counter[str] = Counter()
        self.total_observations = 0   # non-empty slots ever recorded
        self.reroll_count = 0

    def record_shop(self, shop: list[str | None]) -> None:
        """Record one confirmed reroll shop (list of 5 names, None = empty)."""
        self.reroll_count += 1
        for name in shop:
            if name:
                self._counts[name] += 1
                self.total_observations += 1

    def frequency(self, champ: str) -> int:
        return self._counts[champ]

    def counts(self) -> dict[str, int]:
        return dict(self._counts)

    def top(self, n: int = 10) -> list[tuple[str, int]]:
        return self._counts.most_common(n)

    def reset(self) -> None:
        self._counts.clear()
        self.total_observations = 0
        self.reroll_count = 0

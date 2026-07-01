"""
Progressive Commit decision engine (Module 3 core).

Consumes ShopEvents (from Module 2's bus) and drives a 4-stage state machine that
converges on ONE S-Tier comp without thrashing:

  Stage 1  SPONGE            absorb every 1-/2-cost drop; all comps equal.
  Stage 2  INTERSECTION      incoming champs raise per-comp Similarity Scores.
  Stage 3  SOFT_COMMIT       prune whole archetypes with negligible evidence.
  Stage 4  HARD_COMMIT       lock the top comp; never change again (tunnel vision).

Anti-thrashing guarantees:
  * The stage index is MONOTONIC -- it only ever advances.
  * Eliminated archetypes accumulate (union over time); never un-eliminated.
  * After HARD_COMMIT the locked comp is frozen; further shops only update
    momentum for display/target-lock, never the decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

from config import (
    HARD_COMMIT_MARGIN,
    HARD_COMMIT_OBSERVATIONS,
    SOFT_COMMIT_OBSERVATIONS,
    SPONGE_OBSERVATIONS,
)
from engine.archetypes import archetype_evidence, eliminated_archetypes
from engine.comps import Comp, load_comps
from engine.match_stats import MatchStats
from engine.momentum import ShopMomentum
from engine.similarity import CompScore, rank_comps
from vision.shop_state import ShopEvent


class Stage(IntEnum):
    SPONGE = 1
    INTERSECTION = 2
    SOFT_COMMIT = 3
    HARD_COMMIT = 4


@dataclass
class DecisionSnapshot:
    stage: Stage
    ranked: list[CompScore]
    leader: Comp | None
    locked_comp: Comp | None
    eliminated_archetypes: set[str]
    observations: int
    reroll_count: int

    @property
    def committed(self) -> bool:
        return self.locked_comp is not None

    @property
    def win_rate(self) -> float:
        comp = self.locked_comp or self.leader
        return comp.win_rate if comp else 0.0

    @property
    def trajectory(self) -> str:
        comp = self.locked_comp or self.leader
        return comp.name if comp else "(gathering data)"


class DecisionEngine:
    def __init__(self, comps: list[Comp] | None = None):
        self.comps = comps if comps is not None else load_comps()
        self.momentum = ShopMomentum()
        self.stats = MatchStats()          # per-champion appearance tally (reporting)
        self._stage = Stage.SPONGE
        self._eliminated: set[str] = set()   # archetypes, monotonically growing
        self._locked: Comp | None = None
        self._last: DecisionSnapshot | None = None

    # ------------------------------------------------------------------ #
    def observe(self, event: ShopEvent) -> DecisionSnapshot:
        """Feed a ShopEvent. Only true rerolls move momentum/decision/stats."""
        if event.feeds_momentum:
            self.momentum.record_shop(event.shop)
            self.stats.record_reroll(event.shop)
        return self._recompute()

    def observe_shop(self, shop: list[str | None]) -> DecisionSnapshot:
        """Testing / direct entry point: record a reroll shop array."""
        self.momentum.record_shop(shop)
        self.stats.record_reroll(shop)
        return self._recompute()

    # ------------------------------------------------------------------ #
    def _recompute(self) -> DecisionSnapshot:
        obs = self.momentum.total_observations

        # --- Already hard-committed: freeze the decision. ----------------
        if self._locked is not None:
            ranked = rank_comps(self.comps, self.momentum, self._excluded_ids())
            self._last = self._snapshot(Stage.HARD_COMMIT, ranked)
            return self._last

        # --- Advance stage monotonically by observation count. -----------
        self._advance_stage(obs)

        # --- Stage 3+: accumulate archetype eliminations. ----------------
        if self._stage >= Stage.SOFT_COMMIT:
            ev = archetype_evidence(self.comps, self.momentum)
            self._eliminated |= eliminated_archetypes(ev)

        ranked = rank_comps(self.comps, self.momentum, self._excluded_ids())

        # --- Stage 4: attempt hard lock. ---------------------------------
        if self._stage >= Stage.SOFT_COMMIT and obs >= HARD_COMMIT_OBSERVATIONS:
            if self._should_hard_commit(ranked):
                self._locked = ranked[0].comp
                self._stage = Stage.HARD_COMMIT

        self._last = self._snapshot(self._stage, ranked)
        return self._last

    def _advance_stage(self, obs: int) -> None:
        target = Stage.SPONGE
        if obs >= SOFT_COMMIT_OBSERVATIONS:
            target = Stage.SOFT_COMMIT
        elif obs >= SPONGE_OBSERVATIONS:
            target = Stage.INTERSECTION
        # Monotonic: never regress.
        if target > self._stage:
            self._stage = target

    @staticmethod
    def _should_hard_commit(ranked: list[CompScore]) -> bool:
        if not ranked or ranked[0].score <= 0:
            return False
        if len(ranked) == 1:
            return True
        runner = ranked[1].score
        if runner <= 0:
            return True
        return ranked[0].score >= HARD_COMMIT_MARGIN * runner

    def _excluded_ids(self) -> set[str]:
        return {c.id for c in self.comps if c.archetype in self._eliminated}

    def _snapshot(self, stage: Stage, ranked: list[CompScore]) -> DecisionSnapshot:
        leader = ranked[0].comp if ranked and ranked[0].score > 0 else None
        return DecisionSnapshot(
            stage=stage,
            ranked=ranked,
            leader=self._locked or leader,
            locked_comp=self._locked,
            eliminated_archetypes=set(self._eliminated),
            observations=self.momentum.total_observations,
            reroll_count=self.momentum.reroll_count,
        )

    # ------------------------------------------------------------------ #
    def targets_in_shop(self, shop: list[str | None]) -> list[int]:
        """Slot indices to highlight: units belonging to the locked/leading comp.

        Used by Module 4's green Target-Lock box. Prioritizes carries, then core.
        """
        comp = self._locked or (self._last.leader if self._last else None)
        if comp is None:
            return []
        wanted = comp.all_units()
        return [i for i, name in enumerate(shop) if name in wanted]

    def reset(self) -> None:
        self.momentum.reset()
        self.stats.reset()
        self._stage = Stage.SPONGE
        self._eliminated.clear()
        self._locked = None
        self._last = None

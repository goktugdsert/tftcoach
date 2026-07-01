"""
Shop state tracking + the "2/5 State Change" reroll rule (Module 2 core).

The sensor polls at ~45 FPS, so a single reroll is seen across many frames and a
roll-down animation produces transient garbage frames. This tracker turns that
noisy stream into discrete, trustworthy REROLL events using three guards:

  1. Stability confirmation  -- a candidate shop must repeat for CONFIRM_FRAMES
     consecutive scans before it is accepted, rejecting animation flicker.
  2. Scouting freeze         -- if most slots go empty at once (player is scouting
     an opponent), we DO NOT overwrite Last_Valid_Shop, so returning to our own
     board doesn't look like a huge change.
  3. 2/5 rule                -- a True Reroll requires >= REROLL_MIN_CHANGED slots
     to change to a *new, non-empty* champion. A single purchase (1 slot -> empty)
     never counts.

Only True Rerolls feed the downstream "Shop Momentum" accumulator (Module 3).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from config import REROLL_MIN_CHANGED, SCOUTING_EMPTY_THRESHOLD, SHOP_SLOTS
from vision.matcher import SlotMatch

# A candidate shop must survive this many identical consecutive scans to be
# accepted. Keep small: at 45 FPS this is a few ms of settle time.
CONFIRM_FRAMES = 3


ShopArray = list[str | None]  # length-5, name or None(=empty), aligned to slots


@dataclass
class ShopEvent:
    """Result of feeding one scan into the tracker."""

    shop: ShopArray                       # the confirmed current shop (or last valid)
    is_reroll: bool = False               # True only for a confirmed 2/5 reroll
    is_scouting: bool = False             # most slots empty -> frozen, ignored
    changed_count: int = 0                # slots that changed to a new champion
    new_champions: list[str] = field(default_factory=list)  # the incoming champs
    stable: bool = False                  # candidate confirmed this frame

    @property
    def feeds_momentum(self) -> bool:
        return self.is_reroll


def _to_array(scan: list[SlotMatch]) -> ShopArray:
    return [m.name for m in scan]


def _count_empty(shop: ShopArray) -> int:
    return sum(1 for s in shop if s is None)


class ShopStateTracker:
    def __init__(self):
        # Last confirmed, trustworthy shop. Starts unknown (all None).
        self.last_valid: ShopArray = [None] * SHOP_SLOTS
        self._initialized = False

        # Pending candidate awaiting stability confirmation.
        self._candidate: ShopArray | None = None
        self._candidate_streak = 0

    # ------------------------------------------------------------------ #
    def update(self, scan: list[SlotMatch]) -> ShopEvent:
        """Feed one raw scan; return the resulting event."""
        current = _to_array(scan)

        # --- Guard 2: scouting freeze ------------------------------------
        if _count_empty(current) >= SCOUTING_EMPTY_THRESHOLD:
            self._candidate = None
            self._candidate_streak = 0
            return ShopEvent(shop=self.last_valid, is_scouting=True)

        # --- Guard 1: stability confirmation -----------------------------
        if current == self._candidate:
            self._candidate_streak += 1
        else:
            self._candidate = current
            self._candidate_streak = 1

        if self._candidate_streak < CONFIRM_FRAMES:
            # Not yet stable; report current last_valid, no event.
            return ShopEvent(shop=self.last_valid, stable=False)

        # Candidate is now confirmed stable.
        confirmed = current

        # First ever confirmed shop: seed baseline, no reroll emitted.
        if not self._initialized:
            self.last_valid = confirmed
            self._initialized = True
            return ShopEvent(shop=confirmed, stable=True)

        # Already identical to last_valid -> nothing changed.
        if confirmed == self.last_valid:
            return ShopEvent(shop=confirmed, stable=True)

        # --- Guard 3: the 2/5 rule ---------------------------------------
        changed = self._changed_to_new(self.last_valid, confirmed)
        is_reroll = len(changed) >= REROLL_MIN_CHANGED

        event = ShopEvent(
            shop=confirmed,
            is_reroll=is_reroll,
            changed_count=len(changed),
            new_champions=changed,
            stable=True,
        )

        # Adopt the confirmed shop as the new baseline regardless of whether it
        # was a reroll (a purchase still legitimately changes the shop by 1).
        self.last_valid = confirmed
        return event

    # ------------------------------------------------------------------ #
    @staticmethod
    def _changed_to_new(old: ShopArray, new: ShopArray) -> list[str]:
        """Slots whose value changed to a *new, non-empty* champion.

        Transitions to empty (purchases/removals) are intentionally NOT counted,
        so buying a unit can never masquerade as a reroll.
        """
        out: list[str] = []
        for o, n in zip(old, new):
            if n is not None and n != o:
                out.append(n)
        return out

    def reset(self) -> None:
        """Clear state, e.g. between games."""
        self.last_valid = [None] * SHOP_SLOTS
        self._initialized = False
        self._candidate = None
        self._candidate_streak = 0

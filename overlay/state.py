"""
Thread-safe hand-off between the vision/engine thread (producer) and the Qt paint
loop (consumer). The worker writes the latest snapshot + shop here from its own
thread; the overlay's timer reads it on the GUI thread. A single lock guards a
tiny immutable payload, so neither side ever blocks the other meaningfully.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from engine.decision_engine import DecisionSnapshot


@dataclass
class OverlayFrame:
    snapshot: DecisionSnapshot | None = None
    shop: list[str | None] = field(default_factory=list)
    target_indices: list[int] = field(default_factory=list)
    fps: float = 0.0


class OverlayState:
    def __init__(self):
        self._lock = threading.Lock()
        self._frame = OverlayFrame()

    def update(
        self,
        snapshot: DecisionSnapshot,
        shop: list[str | None],
        target_indices: list[int],
        fps: float,
    ) -> None:
        with self._lock:
            self._frame = OverlayFrame(snapshot, list(shop), list(target_indices), fps)

    def read(self) -> OverlayFrame:
        with self._lock:
            return self._frame

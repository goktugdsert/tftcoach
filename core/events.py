"""
Thread-safe event bus. The vision worker (producer) pushes ShopEvents here; the
decision engine and overlay (consumers) drain them. A bounded queue with
drop-oldest semantics keeps the pipeline real-time: if a consumer stalls we lose
stale frames rather than accumulating latency.
"""

from __future__ import annotations

import queue
from typing import Optional

from vision.shop_state import ShopEvent


class EventBus:
    def __init__(self, maxsize: int = 64):
        self._q: "queue.Queue[ShopEvent]" = queue.Queue(maxsize=maxsize)

    def publish(self, event: ShopEvent) -> None:
        """Non-blocking publish; drops the oldest event if the queue is full."""
        try:
            self._q.put_nowait(event)
        except queue.Full:
            try:
                self._q.get_nowait()  # drop oldest
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(event)
            except queue.Full:
                pass

    def get(self, timeout: Optional[float] = None) -> Optional[ShopEvent]:
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    def drain(self) -> list[ShopEvent]:
        """Return all currently-queued events without blocking."""
        out: list[ShopEvent] = []
        while True:
            try:
                out.append(self._q.get_nowait())
            except queue.Empty:
                break
        return out

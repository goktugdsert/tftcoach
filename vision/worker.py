"""
Vision worker thread: the top-level producer for Module 2.

Loop: grab cropped shop ROI -> split into 5 slots -> ORB/SIFT match -> feed the
2/5 state tracker -> publish ShopEvents onto the EventBus. Runs on its own daemon
thread with an FPS governor so it never starves the game of CPU/GPU time.

Design choices for "Zero FPS Drop":
  * Only the ~1200x150 shop strip is captured (see capture.py), never the full frame.
  * Matching runs on the worker thread, off the game's render path.
  * A frame-time budget (1/TARGET_FPS) caps polling; if a scan takes longer than
    the budget we simply skip the sleep and go again (no busy-waiting).
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional

from config import TARGET_FPS, load_roi
from core.events import EventBus
from vision.capture import ShopCapture
from vision.matcher import ChampionMatcher
from vision.shop_state import ShopEvent, ShopStateTracker


class VisionWorker:
    def __init__(
        self,
        bus: EventBus,
        algorithm: str = "ORB",
        target_fps: int = TARGET_FPS,
        on_event: Optional[Callable[[ShopEvent], None]] = None,
    ):
        self.bus = bus
        self.algorithm = algorithm
        self.frame_budget = 1.0 / max(1, target_fps)
        self.on_event = on_event

        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

        # Instantiated inside the thread (mss is not thread-safe; see capture.py).
        self._capture: Optional[ShopCapture] = None
        self._matcher: Optional[ChampionMatcher] = None
        self._tracker = ShopStateTracker()

        # Lightweight telemetry for the overlay / debugging.
        self.measured_fps: float = 0.0
        self.reroll_count: int = 0

    # ------------------------------------------------------------------ #
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="VisionWorker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    # ------------------------------------------------------------------ #
    def _run(self) -> None:
        # Heavy init happens on-thread so template loading never blocks the caller.
        self._matcher = ChampionMatcher(algorithm=self.algorithm)
        self._capture = ShopCapture(load_roi())

        ema_dt = self.frame_budget  # exponential moving average of frame time
        try:
            while not self._stop.is_set():
                t0 = time.perf_counter()

                frame = self._capture.grab()
                slots = self._capture.slot_crops(frame)
                scan = self._matcher.scan_shop(slots)
                event = self._tracker.update(scan)

                if event.is_reroll:
                    self.reroll_count += 1
                # Publish every stable event; downstream decides what to use.
                if event.stable or event.is_reroll:
                    self.bus.publish(event)
                    if self.on_event:
                        self.on_event(event)

                dt = time.perf_counter() - t0
                ema_dt = 0.9 * ema_dt + 0.1 * dt
                self.measured_fps = 1.0 / ema_dt if ema_dt > 0 else 0.0

                # FPS governor: sleep off the remaining budget, if any.
                remaining = self.frame_budget - dt
                if remaining > 0:
                    self._stop.wait(remaining)
        finally:
            if self._capture:
                self._capture.close()

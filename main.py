"""
TFT AI Coach -- live entry point. Wires the three live modules together:

    Module 2 (Eyes)   VisionWorker  --ShopEvent-->
    Module 3 (Brain)  DecisionEngine --DecisionSnapshot-->
    Module 4 (Face)   Overlay        green Target-Lock box + routing panel

The vision worker runs on its own thread and pushes results into a thread-safe
OverlayState; the Qt overlay repaints from that state on the GUI (main) thread.

Run:
    py -3 main.py                 # full overlay (needs PySide6)
    py -3 main.py --headless      # no Qt: print the routing panel to the console
    py -3 main.py --algo SIFT

Before first run: build templates (tools/extract_faces) and calibrate the ROI
(tools/calibrate_roi).
"""

from __future__ import annotations

import argparse
import sys
import time

from config import DATA_DIR, MONITOR_INDEX, load_roi
from core.events import EventBus
from engine.decision_engine import DecisionEngine
from overlay.state import OverlayState
from vision.capture import compute_region
from vision.worker import VisionWorker


def build_pipeline(algorithm: str):
    """Construct the shared objects used by both overlay and headless modes."""
    roi = load_roi()
    region = compute_region(roi, MONITOR_INDEX)
    state = OverlayState()
    engine = DecisionEngine()      # reads data/meta_comps.json
    bus = EventBus()

    def on_event(event):
        # Runs on the worker thread. Only this thread touches the engine.
        if not event.stable:
            return
        snapshot = engine.observe(event)           # records momentum iff reroll
        targets = engine.targets_in_shop(event.shop)
        state.update(snapshot, event.shop, targets, worker.measured_fps)

    worker = VisionWorker(bus, algorithm=algorithm, on_event=on_event)
    return worker, engine, state, region


def run_overlay(algorithm: str, screen_index: int) -> int:
    try:
        from overlay.overlay_app import run_overlay as start_overlay
    except ImportError as exc:
        print(f"Overlay needs PySide6 ({exc}). Install it or use --headless:")
        print("    pip install PySide6")
        return 1

    worker, engine, state, region = build_pipeline(algorithm)
    worker.start()
    print("Overlay running. Open TFT; clicks pass through. Close the app to stop.")
    app = start_overlay(state, region, screen_index)
    try:
        code = app.exec()
    finally:
        worker.stop()
        _save_stats(engine)
    return code


def _save_stats(engine) -> None:
    """Persist the per-champion appearance tally for post-game review."""
    path = DATA_DIR / "match_stats.json"
    engine.stats.save(path)
    s = engine.stats.summary()
    print(f"\nMatch stats: {s['total_rerolls']} rerolls, "
          f"{s['unique_champions']} unique champions seen.")
    if s["most_seen"]:
        print("Most seen: " + ", ".join(f"{n} x{c}" for n, c in s["most_seen"]))
    print(f"Full tally saved to {path}")


def run_headless(algorithm: str) -> int:
    """Qt-free mode: drive the pipeline and print the routing panel."""
    from overlay.routing_panel import panel_lines

    worker, engine, state, _region = build_pipeline(algorithm)
    worker.start()
    print("Headless mode. Ctrl+C to stop.\n")
    try:
        while True:
            time.sleep(0.5)
            frame = state.read()
            if frame.snapshot is None:
                continue
            lines = panel_lines(frame.snapshot)
            tgt = frame.target_indices
            print("\x1b[2J\x1b[H", end="")  # clear screen
            print(f"fps ~{worker.measured_fps:.0f}   shop={frame.shop}")
            print(f"target slots (green box): {tgt}")
            print("-" * 48)
            print("\n".join(lines))
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        worker.stop()
        _save_stats(engine)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="TFT AI Coach")
    parser.add_argument("--headless", action="store_true", help="no Qt; console output")
    parser.add_argument("--algo", default="ORB", choices=["ORB", "SIFT"])
    parser.add_argument("--screen", type=int, default=0, help="overlay screen index")
    args = parser.parse_args()
    if args.headless:
        return run_headless(args.algo)
    return run_overlay(args.algo, args.screen)


if __name__ == "__main__":
    sys.exit(main())

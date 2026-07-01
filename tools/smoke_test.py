"""
Live smoke-test harness for Module 2 (The Eyes).

Two modes:

  python -m tools.smoke_test --snapshot
      Grab ONE frame of the shop ROI, save it (and the 5 slot crops) to
      data/debug/, and print what each slot matched. Use this FIRST to verify
      your ROI is aligned and to read real-world match confidence before
      trusting the live loop. If the saved ROI png doesn't tightly frame the
      5 shop cards, re-run tools/calibrate_roi.py.

  python -m tools.smoke_test            (live loop)
      Start the VisionWorker and stream events: prints the confirmed shop on
      every stable change, flags TRUE REROLLS (the 2/5 rule), shows measured
      FPS, and ignores scouting. Ctrl+C to stop. Play a game (or just open the
      shop and roll) and watch rerolls register in real time.

Run with `py -3` on Windows if `python` resolves to the Store stub.
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2

from config import DATA_DIR, load_roi
from core.events import EventBus
from vision.capture import ShopCapture
from vision.matcher import ChampionMatcher
from vision.worker import VisionWorker


def _fmt_shop(shop, confidences=None) -> str:
    """Render a 5-slot shop array as '[ahri jinx --- vi zed]'."""
    cells = []
    for i, name in enumerate(shop):
        label = name if name else "---"
        if confidences is not None and confidences[i] is not None:
            label = f"{label}({confidences[i]:.2f})"
        cells.append(f"{label:<14}")
    return "[ " + " ".join(cells) + "]"


# --------------------------------------------------------------------------- #
def snapshot(algorithm: str) -> int:
    """One-shot capture + match, with debug images saved for ROI verification."""
    debug_dir = DATA_DIR / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)

    matcher = ChampionMatcher(algorithm=algorithm)
    print(f"Loaded {matcher.loaded_count} templates ({algorithm}).")

    with ShopCapture(load_roi()) as cap:
        print(f"Capturing region: {cap.region}")
        frame = cap.grab()
        crops = cap.slot_crops(frame)

    cv2.imwrite(str(debug_dir / "roi.png"), frame)
    matches = matcher.scan_shop(crops)
    names, confs = [], []
    for i, (crop, m) in enumerate(zip(crops, matches)):
        cv2.imwrite(str(debug_dir / f"slot_{i}.png"), crop)
        names.append(m.name)
        confs.append(m.confidence)

    print("Matched shop:", _fmt_shop(names, confs))
    print(f"Debug images written to {debug_dir}  (open roi.png to check alignment).")
    low = [i for i, c in enumerate(confs) if c < 0.5]
    if low:
        print(f"NOTE: slots {low} matched weakly. If the shop clearly had champions "
              "there, the CDN splash art differs from the shop card -- consider "
              "rebuilding templates from real shop-card crops.")
    return 0


# --------------------------------------------------------------------------- #
def live(algorithm: str) -> int:
    bus = EventBus()
    worker = VisionWorker(bus, algorithm=algorithm)
    print(f"Starting VisionWorker ({algorithm}). Open the TFT shop and roll. Ctrl+C to stop.\n")
    worker.start()

    last_fps_print = 0.0
    try:
        while True:
            event = bus.get(timeout=0.5)
            now = time.perf_counter()

            if event is not None and event.stable:
                if event.is_reroll:
                    print(f"  >>> TRUE REROLL  (+{event.changed_count} new)  "
                          f"{_fmt_shop(event.shop)}  new={event.new_champions}")
                else:
                    print(f"      shop update      {_fmt_shop(event.shop)}")

            # Heartbeat FPS line ~ every 2s so you can confirm the loop is alive.
            if now - last_fps_print > 2.0:
                print(f"      [fps ~{worker.measured_fps:4.1f} | rerolls={worker.reroll_count}]")
                last_fps_print = now
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        worker.stop()
    print(f"Done. Total true rerolls detected: {worker.reroll_count}")
    return 0


# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description="Module 2 live smoke test.")
    parser.add_argument("--snapshot", action="store_true",
                        help="One-shot capture + match with debug images.")
    parser.add_argument("--algo", default="ORB", choices=["ORB", "SIFT"])
    args = parser.parse_args()
    return snapshot(args.algo) if args.snapshot else live(args.algo)


if __name__ == "__main__":
    sys.exit(main())

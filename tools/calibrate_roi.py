"""
One-time ROI calibration. Cross-platform, no UI-anchor detection.

Grabs a full screenshot of the chosen monitor, lets you drag a rectangle over the
5-slot shop strip, and saves it to roi_config.json as normalized fractions so it
survives resolution changes. Run once per machine/resolution:

    python -m tools.calibrate_roi              # primary monitor
    python -m tools.calibrate_roi --monitor 2  # second monitor

Controls: drag a box -> press ENTER to save, R to redo, ESC to cancel.
"""

from __future__ import annotations

import argparse
import sys

import cv2
import mss
import numpy as np

from config import MONITOR_INDEX, ShopROI, save_roi


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate the TFT shop ROI.")
    parser.add_argument("--monitor", type=int, default=MONITOR_INDEX)
    args = parser.parse_args()

    with mss.mss() as sct:
        if args.monitor >= len(sct.monitors):
            print(f"Monitor {args.monitor} not found. Available: 1..{len(sct.monitors) - 1}")
            return 1
        mon = sct.monitors[args.monitor]
        shot = np.asarray(sct.grab(mon), dtype=np.uint8)[:, :, :3]

    mon_w, mon_h = mon["width"], mon["height"]
    print(f"Monitor {args.monitor}: {mon_w}x{mon_h}. Drag a box over the 5 shop slots.")

    # Scale the preview down if the screen is larger than the window budget.
    scale = min(1.0, 1600 / mon_w)
    preview = cv2.resize(shot, (int(mon_w * scale), int(mon_h * scale)))

    win = "Calibrate shop ROI  |  drag box, ENTER=save  R=redo  ESC=cancel"
    box = cv2.selectROI(win, preview, showCrosshair=False, fromCenter=False)
    cv2.destroyAllWindows()

    x, y, w, h = box
    if w == 0 or h == 0:
        print("No region selected. Cancelled.")
        return 1

    # Un-scale to physical pixels, then normalize to fractions of the monitor.
    roi = ShopROI(
        left=(x / scale) / mon_w,
        top=(y / scale) / mon_h,
        width=(w / scale) / mon_w,
        height=(h / scale) / mon_h,
    )
    save_roi(roi)
    print("Saved roi_config.json:")
    print(f"  left={roi.left:.4f} top={roi.top:.4f} width={roi.width:.4f} height={roi.height:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

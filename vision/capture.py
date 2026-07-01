"""
Cropped high-FPS screen capture of the shop ROI.

Uses `mss`, which is genuinely cross-platform (Quartz on macOS, GDI on Windows)
and captures a *cropped* region directly — we never grab the full screen, so this
stays cheap enough to poll at 30-60 FPS with near-zero FPS impact on the game.

Retina note: mss reports monitor sizes in physical pixels on macOS, which is what
we want — the normalized ROI in config.py scales correctly to both HiDPI and
standard displays because it is a fraction of whatever mss reports.
"""

from __future__ import annotations

import numpy as np

try:
    import mss
except ImportError as exc:  # pragma: no cover - dependency guard
    raise ImportError("mss is required for capture. Run: pip install mss") from exc

from config import MONITOR_INDEX, ShopROI


def compute_region(roi: ShopROI, monitor_index: int = MONITOR_INDEX) -> dict:
    """Resolve the absolute pixel region for a ROI without holding a capture open.

    Used by the overlay (Module 4) to place Target-Lock boxes over the same pixels
    the sensor reads, and by callers that need geometry before a worker starts.
    """
    with mss.mss() as sct:
        mon = sct.monitors[monitor_index]
        return roi.to_pixels(mon["left"], mon["top"], mon["width"], mon["height"])


class ShopCapture:
    """Grabs BGR frames of the shop ROI. One instance per capture thread.

    `mss` objects are NOT thread-safe, so each worker thread must own its own
    ShopCapture rather than sharing a single sct handle.
    """

    def __init__(self, roi: ShopROI, monitor_index: int = MONITOR_INDEX):
        self.roi = roi
        self.monitor_index = monitor_index
        self._sct = mss.mss()

        mon = self._sct.monitors[monitor_index]
        self._region = roi.to_pixels(mon["left"], mon["top"], mon["width"], mon["height"])

    @property
    def region(self) -> dict:
        """The absolute {top,left,width,height} pixel region being captured."""
        return self._region

    def grab(self) -> np.ndarray:
        """Capture the shop ROI and return it as a BGR uint8 ndarray (H, W, 3)."""
        shot = self._sct.grab(self._region)
        # mss returns BGRA; drop alpha, keep BGR for OpenCV consistency.
        frame = np.asarray(shot, dtype=np.uint8)[:, :, :3]
        return frame

    def slot_crops(self, frame: np.ndarray) -> list[np.ndarray]:
        """Split a shop frame into 5 equal-width slot crops, left to right."""
        w = frame.shape[1]
        step = w // 5
        return [frame[:, i * step:(i + 1) * step] for i in range(5)]

    def close(self) -> None:
        self._sct.close()

    def __enter__(self) -> "ShopCapture":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

"""
Target-Lock geometry (Qt-free, unit-testable).

Converts the sensor's absolute-pixel shop region into per-slot rectangles in the
overlay window's LOCAL logical coordinates, so a green box lands exactly over the
shop card the engine wants you to buy.

The one cross-platform subtlety is HiDPI: mss reports the shop region in PHYSICAL
pixels, but Qt paints in LOGICAL points. On a Retina Mac (or a Windows display at
150% scale) devicePixelRatio (dpr) > 1, so we divide physical coords by dpr and
subtract the screen's physical origin. Getting this wrong is why boxes drift on
Retina -- hence it lives in one tested function.
"""

from __future__ import annotations

from config import SHOP_SLOTS


def slot_rects_local(
    region: dict,
    dpr: float = 1.0,
    origin_x_phys: float = 0.0,
    origin_y_phys: float = 0.0,
    slots: int = SHOP_SLOTS,
) -> list[tuple[float, float, float, float]]:
    """Return `slots` (x, y, w, h) rects in local logical coords, left to right.

    region          : mss-style {left, top, width, height} in physical pixels.
    dpr             : devicePixelRatio of the target screen.
    origin_*_phys   : the overlay window's top-left in physical pixels (the screen
                      origin), so results are local to the window.
    """
    left = region["left"]
    top = region["top"]
    width = region["width"]
    height = region["height"]
    step = width / slots

    rects: list[tuple[float, float, float, float]] = []
    for i in range(slots):
        px = left + i * step
        rects.append(
            (
                (px - origin_x_phys) / dpr,
                (top - origin_y_phys) / dpr,
                step / dpr,
                height / dpr,
            )
        )
    return rects


def highlighted_rects(
    region: dict,
    target_indices: list[int],
    dpr: float = 1.0,
    origin_x_phys: float = 0.0,
    origin_y_phys: float = 0.0,
) -> list[tuple[float, float, float, float]]:
    """Only the rects for slots the engine flagged (targets_in_shop)."""
    all_rects = slot_rects_local(region, dpr, origin_x_phys, origin_y_phys)
    return [all_rects[i] for i in target_indices if 0 <= i < len(all_rects)]

"""
Transparent, click-through overlay window (PySide6).

Cross-platform strategy (macOS + Windows), per the project constraints:
  * FramelessWindowHint + WindowStaysOnTopHint + Tool  -> borderless always-on-top
    layer that doesn't show in the taskbar/dock or steal focus.
  * WA_TranslucentBackground                            -> real transparency; we
    paint only the panel and boxes, everything else stays see-through.
  * WindowTransparentForInput                           -> clicks pass THROUGH to
    the game beneath. This single Qt flag is honored on both macOS and Windows,
    so we avoid any OS-specific WS_EX_TRANSPARENT / NSWindow hacks.

The window covers one whole screen so a Target-Lock box can be drawn anywhere the
shop sits. It repaints from OverlayState on a timer -- the vision/engine thread
never touches Qt objects directly (Qt is not thread-safe).
"""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from overlay.routing_panel import build_panel
from overlay.state import OverlayState
from overlay.target_lock import highlighted_rects

# Palette
_GREEN = QtGui.QColor(46, 230, 108)
_PANEL_BG = QtGui.QColor(12, 14, 20, 205)
_PANEL_ACCENT = QtGui.QColor(46, 230, 108, 235)
_TEXT = QtGui.QColor(235, 240, 245)
_SUBTLE = QtGui.QColor(150, 160, 175)
_LOCK_GOLD = QtGui.QColor(255, 205, 70)


class OverlayWindow(QtWidgets.QWidget):
    def __init__(self, state: OverlayState, region: dict, screen_index: int = 0):
        super().__init__(
            None,
            QtCore.Qt.FramelessWindowHint
            | QtCore.Qt.WindowStaysOnTopHint
            | QtCore.Qt.Tool,
        )
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        self.setAttribute(QtCore.Qt.WA_ShowWithoutActivating, True)
        self.setWindowFlag(QtCore.Qt.WindowTransparentForInput, True)  # click-through

        self._state = state
        self._region = region

        screens = QtWidgets.QApplication.screens()
        self._screen = screens[min(screen_index, len(screens) - 1)]
        geo = self._screen.geometry()
        self.setGeometry(geo)

        # Physical origin of this screen, for HiDPI-correct box placement.
        self._dpr = self._screen.devicePixelRatio()
        self._origin_x_phys = geo.x() * self._dpr
        self._origin_y_phys = geo.y() * self._dpr

        # ~30 Hz repaint; cheap because we only draw a panel + a few boxes.
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self.update)
        self._timer.start(33)

    # ------------------------------------------------------------------ #
    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        frame = self._state.read()
        if frame.snapshot is None:
            return
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        self._draw_target_boxes(p, frame)
        self._draw_panel(p, frame)
        p.end()

    # ------------------------------------------------------------------ #
    def _draw_target_boxes(self, p: QtGui.QPainter, frame) -> None:
        rects = highlighted_rects(
            self._region,
            frame.target_indices,
            self._dpr,
            self._origin_x_phys,
            self._origin_y_phys,
        )
        pen = QtGui.QPen(_GREEN, 4)
        p.setPen(pen)
        p.setBrush(QtCore.Qt.NoBrush)
        for (x, y, w, h) in rects:
            p.drawRoundedRect(QtCore.QRectF(x, y, w, h), 6, 6)
            # A soft outer glow line for visibility over bright card art.
            p.setPen(QtGui.QPen(QtGui.QColor(46, 230, 108, 90), 8))
            p.drawRoundedRect(QtCore.QRectF(x - 2, y - 2, w + 4, h + 4), 8, 8)
            p.setPen(pen)

    def _draw_panel(self, p: QtGui.QPainter, frame) -> None:
        m = build_panel(frame.snapshot)
        x, y, w = 24, 24, 320
        line_h = 24
        rows = 3 + (1 if m.contenders and not m.committed else 0) + (1 if m.eliminated else 0)
        h = 70 + rows * line_h

        # Panel background card.
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(_PANEL_BG)
        p.drawRoundedRect(QtCore.QRectF(x, y, w, h), 12, 12)
        # Accent bar (gold when hard-locked, green otherwise).
        p.setBrush(_LOCK_GOLD if m.committed else _PANEL_ACCENT)
        p.drawRoundedRect(QtCore.QRectF(x, y, 6, h), 3, 3)

        tx = x + 20
        ty = y + 34

        title_font = QtGui.QFont("Segoe UI", 14, QtGui.QFont.Bold)
        body_font = QtGui.QFont("Segoe UI", 10)
        small_font = QtGui.QFont("Segoe UI", 9)

        # Trajectory + lock badge
        p.setFont(title_font)
        p.setPen(_TEXT)
        p.drawText(tx, ty, m.trajectory)
        badge = "LOCKED" if m.committed else "TRACKING"
        p.setFont(small_font)
        p.setPen(_LOCK_GOLD if m.committed else _SUBTLE)
        p.drawText(tx + 190, ty, badge)

        ty += line_h + 4
        p.setFont(body_font)
        p.setPen(_TEXT)
        p.drawText(tx, ty, f"Win rate  {m.win_rate_pct}")
        p.setPen(_SUBTLE)
        p.drawText(tx + 150, ty, f"Phase {m.phase}")

        ty += line_h
        p.setFont(small_font)
        p.setPen(_SUBTLE)
        p.drawText(tx, ty, f"Observations {m.observations}   ·   {frame.fps:.0f} fps")

        if m.contenders and not m.committed:
            ty += line_h
            p.setPen(_TEXT)
            conts = "   ".join(f"{n} {s:.0f}" for n, s in m.contenders)
            p.drawText(tx, ty, conts)

        if m.eliminated:
            ty += line_h
            p.setPen(QtGui.QColor(210, 90, 90))
            p.drawText(tx, ty, "Eliminated: " + ", ".join(m.eliminated))


def run_overlay(state: OverlayState, region: dict, screen_index: int = 0) -> QtWidgets.QApplication:
    """Create the QApplication + window. Caller runs app.exec()."""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    win = OverlayWindow(state, region, screen_index)
    win.show()
    # Keep a reference on the app so it isn't garbage-collected.
    app._overlay_win = win  # type: ignore[attr-defined]
    return app

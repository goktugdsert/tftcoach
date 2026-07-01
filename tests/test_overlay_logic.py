"""
Tests for Module 4's Qt-free logic: Target-Lock geometry (incl. HiDPI) and
routing-panel content. No display or PySide6 required.

    py -3 tests/test_overlay_logic.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.comps import Comp
from engine.decision_engine import DecisionEngine
from overlay.routing_panel import build_panel, panel_lines
from overlay.target_lock import highlighted_rects, slot_rects_local

REGION = {"left": 600, "top": 980, "width": 800, "height": 100}


def test_five_slots_tile_the_region():
    rects = slot_rects_local(REGION, dpr=1.0)
    assert len(rects) == 5
    assert rects[0][0] == 600          # first slot starts at region left
    assert rects[0][2] == 160          # 800 / 5
    # slots are contiguous and cover the full width
    assert rects[-1][0] + rects[-1][2] == 600 + 800


def test_hidpi_halves_logical_coords():
    """Retina @ dpr=2: physical 800px wide region -> 400 logical points."""
    rects = slot_rects_local(REGION, dpr=2.0)
    assert rects[0][0] == 300          # 600 / 2
    assert rects[0][2] == 80           # 160 / 2
    assert rects[0][3] == 50           # height 100 / 2


def test_origin_offset_makes_coords_window_local():
    # Screen starts at physical x=1920 (second monitor); box should be local.
    rects = slot_rects_local(REGION, dpr=1.0, origin_x_phys=1920)
    assert rects[0][0] == 600 - 1920


def test_highlighted_rects_selects_only_targets():
    rects = highlighted_rects(REGION, target_indices=[1, 3], dpr=1.0)
    assert len(rects) == 2
    assert rects[0][0] == 600 + 160    # slot 1
    assert rects[1][0] == 600 + 3 * 160


def test_highlighted_rects_ignores_out_of_range():
    rects = highlighted_rects(REGION, target_indices=[4, 9, -1], dpr=1.0)
    assert len(rects) == 1             # only slot 4 is valid


# --- panel content ---------------------------------------------------------- #
def _engine_locked_on_ap():
    comps = [
        Comp("ap", "AP Sorcerers", "S", 0.63, "AP",
             carries=("asol",), core=("viktor",), early=("veigar", "tf")),
        Comp("ad", "AD Marksmen", "S", 0.61, "AD",
             carries=("xayah",), core=("corki",), early=("cait", "ezreal")),
    ]
    e = DecisionEngine(comps)
    snap = None
    for _ in range(10):
        snap = e.observe_shop(["veigar", "tf", "viktor", "asol", None])
    return e, snap


def test_panel_reflects_hard_commit():
    _e, snap = _engine_locked_on_ap()
    m = build_panel(snap)
    assert m.committed
    assert m.trajectory == "AP Sorcerers"
    assert m.win_rate_pct == "63%"
    assert "Hard Commit" in m.phase


def test_panel_lines_show_lock_badge():
    _e, snap = _engine_locked_on_ap()
    lines = panel_lines(snap)
    assert any("LOCKED" in ln for ln in lines)
    assert any("AP Sorcerers" in ln for ln in lines)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        try:
            fn(); print("PASS", fn.__name__); passed += 1
        except AssertionError as ex:
            print("FAIL", fn.__name__, "->", ex)
        except Exception as ex:
            print("ERROR", fn.__name__, "->", type(ex).__name__, ex)
    print(f"\n{passed}/{len(fns)} passed")

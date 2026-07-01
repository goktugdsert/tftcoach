"""
Tests for the "2/5 State Change" rule -- the correctness spine of Module 2.

Run: python -m pytest tests/test_shop_state.py -v
(No screen or images needed; the tracker is fed synthetic SlotMatch scans.)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow running from anywhere

from vision.matcher import SlotMatch
from vision.shop_state import CONFIRM_FRAMES, ShopStateTracker


def scan(*names: str | None) -> list[SlotMatch]:
    """Build a 5-slot scan from champion names (None = empty)."""
    assert len(names) == 5
    return [SlotMatch(n, 1.0 if n else 0.0) for n in names]


def feed_stable(tracker: ShopStateTracker, s: list[SlotMatch]):
    """Feed a scan CONFIRM_FRAMES times so it passes stability, return last event."""
    event = None
    for _ in range(CONFIRM_FRAMES):
        event = tracker.update(s)
    return event


def test_baseline_seed_is_not_a_reroll():
    t = ShopStateTracker()
    ev = feed_stable(t, scan("ahri", "jinx", "poppy", "vi", "zed"))
    assert ev.stable
    assert not ev.is_reroll


def test_full_reroll_counts():
    t = ShopStateTracker()
    feed_stable(t, scan("ahri", "jinx", "poppy", "vi", "zed"))
    ev = feed_stable(t, scan("garen", "lux", "ashe", "nami", "sett"))
    assert ev.is_reroll
    assert ev.changed_count == 5
    assert set(ev.new_champions) == {"garen", "lux", "ashe", "nami", "sett"}


def test_two_slot_change_is_a_reroll():
    t = ShopStateTracker()
    feed_stable(t, scan("ahri", "jinx", "poppy", "vi", "zed"))
    ev = feed_stable(t, scan("garen", "lux", "poppy", "vi", "zed"))
    assert ev.is_reroll
    assert ev.changed_count == 2


def test_single_purchase_is_not_a_reroll():
    """One slot -> empty (bought a unit). Must NOT count."""
    t = ShopStateTracker()
    feed_stable(t, scan("ahri", "jinx", "poppy", "vi", "zed"))
    ev = feed_stable(t, scan("ahri", None, "poppy", "vi", "zed"))
    assert not ev.is_reroll
    assert ev.changed_count == 0  # transition to empty is not "a new champion"


def test_single_slot_swap_is_not_a_reroll():
    """Only one slot changes to a new champ -> below the 2/5 threshold."""
    t = ShopStateTracker()
    feed_stable(t, scan("ahri", "jinx", "poppy", "vi", "zed"))
    ev = feed_stable(t, scan("ahri", "lux", "poppy", "vi", "zed"))
    assert not ev.is_reroll
    assert ev.changed_count == 1


def test_scouting_all_empty_is_frozen_not_reroll():
    t = ShopStateTracker()
    feed_stable(t, scan("ahri", "jinx", "poppy", "vi", "zed"))
    ev = t.update(scan(None, None, None, None, None))
    assert ev.is_scouting
    assert not ev.is_reroll
    # last_valid must be preserved through the scout.
    assert t.last_valid == ["ahri", "jinx", "poppy", "vi", "zed"]


def test_return_from_scouting_does_not_false_trigger():
    t = ShopStateTracker()
    feed_stable(t, scan("ahri", "jinx", "poppy", "vi", "zed"))
    t.update(scan(None, None, None, None, None))          # scout away
    ev = feed_stable(t, scan("ahri", "jinx", "poppy", "vi", "zed"))  # come back, same shop
    assert not ev.is_reroll


def test_animation_flicker_is_rejected_until_stable():
    """A single garbage frame must not be accepted as a new shop."""
    t = ShopStateTracker()
    feed_stable(t, scan("ahri", "jinx", "poppy", "vi", "zed"))
    # One flicker frame, not repeated -> never confirmed.
    ev = t.update(scan("garen", "lux", "ashe", "nami", "sett"))
    assert not ev.is_reroll
    assert not ev.stable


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

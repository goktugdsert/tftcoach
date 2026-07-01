"""
Tests for the Progressive Commit engine (Module 3).

Uses a self-contained synthetic comp set (no meta_comps.json / images needed) so
the stage logic is validated in isolation. Run directly:

    py -3 tests/test_decision_engine.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.comps import Comp
from engine.decision_engine import DecisionEngine, Stage


def make_comps() -> list[Comp]:
    return [
        Comp("ap", "AP Sorcerers", "S", 0.63, "AP",
             carries=("asol", "karma"), core=("viktor", "aurora"), early=("veigar", "tf")),
        Comp("ad", "AD Marksmen", "S", 0.61, "AD",
             carries=("xayah", "jhin"), core=("corki", "mf"), early=("cait", "ezreal")),
        Comp("bruiser", "Bruisers", "S", 0.59, "AD",
             carries=("yi", "graves"), core=("jax", "gnar"), early=("aatrox", "briar")),
    ]


def ap_shop():   # a shop full of AP-comp units
    return ["veigar", "tf", "viktor", "aurora", "karma"]


def ad_shop():
    return ["cait", "ezreal", "corki", "xayah", "jhin"]


def test_starts_in_sponge():
    e = DecisionEngine(make_comps())
    snap = e.observe_shop(["veigar", "tf", None, None, None])
    assert snap.stage == Stage.SPONGE
    assert snap.locked_comp is None


def test_advances_to_intersection_then_soft_commit():
    e = DecisionEngine(make_comps())
    snap = None
    # Feed AP shops; 5 obs each. 3 rerolls = 15 obs -> past SPONGE(12).
    for _ in range(3):
        snap = e.observe_shop(ap_shop())
    assert snap.stage >= Stage.INTERSECTION
    # Keep feeding to cross SOFT_COMMIT(24).
    for _ in range(3):
        snap = e.observe_shop(ap_shop())
    assert snap.stage >= Stage.SOFT_COMMIT
    assert snap.leader.id == "ap"


def test_soft_commit_eliminates_starved_archetype():
    """Only AP units ever drop -> the AD archetype must be eliminated."""
    e = DecisionEngine(make_comps())
    snap = None
    for _ in range(6):
        snap = e.observe_shop(ap_shop())
    assert "AD" in snap.eliminated_archetypes
    surviving = {cs.comp.archetype for cs in snap.ranked}
    assert "AD" not in surviving


def test_hard_commit_locks_and_never_changes():
    e = DecisionEngine(make_comps())
    snap = None
    for _ in range(10):            # plenty of AP evidence -> lock AP
        snap = e.observe_shop(ap_shop())
    assert snap.stage == Stage.HARD_COMMIT
    assert snap.locked_comp is not None
    assert snap.locked_comp.id == "ap"

    # Now flood the shop with AD units: the lock must NOT move.
    for _ in range(20):
        snap = e.observe_shop(ad_shop())
    assert snap.stage == Stage.HARD_COMMIT
    assert snap.locked_comp.id == "ap"   # tunnel vision holds


def test_stage_is_monotonic():
    e = DecisionEngine(make_comps())
    stages = []
    for _ in range(12):
        stages.append(int(e.observe_shop(ap_shop()).stage))
    assert stages == sorted(stages), f"stage regressed: {stages}"


def test_win_rate_and_trajectory_surface():
    e = DecisionEngine(make_comps())
    snap = None
    for _ in range(10):
        snap = e.observe_shop(ap_shop())
    assert abs(snap.win_rate - 0.63) < 1e-9
    assert snap.trajectory == "AP Sorcerers"


def test_targets_in_shop_highlights_comp_units():
    e = DecisionEngine(make_comps())
    for _ in range(10):
        e.observe_shop(ap_shop())
    # Locked on AP. A mixed shop -> only AP-unit slots flagged.
    idx = e.targets_in_shop(["cait", "veigar", "jhin", "karma", None])
    assert idx == [1, 3]   # veigar, karma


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

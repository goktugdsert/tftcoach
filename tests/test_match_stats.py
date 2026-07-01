"""
Tests for MatchStats (per-champion appearance tally on true rerolls) and its
integration into the DecisionEngine.

    py -3 tests/test_match_stats.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.comps import Comp
from engine.decision_engine import DecisionEngine
from engine.match_stats import MatchStats
from vision.shop_state import ShopEvent

COSTS = {"veigar": 1, "twistedfate": 1, "viktor": 3, "karma": 4, "aurelionsol": 4}


def test_counts_accumulate_across_rerolls():
    s = MatchStats(COSTS)
    s.record_reroll(["veigar", "twistedfate", None, "viktor", "karma"])
    s.record_reroll(["veigar", "viktor", "viktor", None, None])
    assert s.count("veigar") == 2
    assert s.count("viktor") == 3          # 1 + 2 (two viktor slots)
    assert s.count("karma") == 1
    assert s.total_rerolls == 2


def test_empty_slots_ignored():
    s = MatchStats(COSTS)
    s.record_reroll([None, None, None, None, None])
    assert s.total_appearances() == 0
    assert s.total_rerolls == 1            # the reroll still counts, just no champs


def test_totals_and_unique():
    s = MatchStats(COSTS)
    s.record_reroll(["veigar", "veigar", "viktor", None, None])
    assert s.total_appearances() == 3
    assert s.unique_champions() == 2


def test_by_cost_breakdown():
    s = MatchStats(COSTS)
    s.record_reroll(["veigar", "twistedfate", "viktor", "karma", "aurelionsol"])
    bc = s.by_cost()
    assert bc[1] == 2      # veigar + twistedfate
    assert bc[3] == 1      # viktor
    assert bc[4] == 2      # karma + aurelionsol


def test_most_common_and_summary():
    s = MatchStats(COSTS)
    for _ in range(3):
        s.record_reroll(["veigar", "viktor", None, None, None])
    top = s.most_common(1)
    assert top[0] == ("veigar", 3) or top[0] == ("viktor", 3)
    summ = s.summary()
    assert summ["total_rerolls"] == 3
    assert summ["total_appearances"] == 6


def test_reset_clears():
    s = MatchStats(COSTS)
    s.record_reroll(["veigar", None, None, None, None])
    s.reset()
    assert s.total_appearances() == 0 and s.total_rerolls == 0


def test_to_dict_serializable():
    import json
    s = MatchStats(COSTS)
    s.record_reroll(["veigar", "viktor", None, None, None])
    d = s.to_dict()
    json.dumps(d)  # must not raise
    assert d["champions"]["veigar"]["cost"] == 1


# --- engine integration ---------------------------------------------------- #
def _comps():
    return [Comp("ap", "AP", "S", 0.6, "AP", carries=("karma",), core=("viktor",),
                 early=("veigar", "twistedfate"))]


def test_engine_records_stats_on_reroll_only():
    e = DecisionEngine(_comps())
    # A reroll event -> counted.
    e.observe(ShopEvent(shop=["veigar", "viktor", None, None, None], is_reroll=True))
    assert e.stats.count("veigar") == 1
    assert e.stats.total_rerolls == 1
    # A stable, non-reroll event -> NOT counted (feeds_momentum is False).
    e.observe(ShopEvent(shop=["karma", "karma", None, None, None], is_reroll=False, stable=True))
    assert e.stats.count("karma") == 0
    assert e.stats.total_rerolls == 1


def test_engine_reset_clears_stats():
    e = DecisionEngine(_comps())
    e.observe_shop(["veigar", "viktor", None, None, None])
    assert e.stats.total_appearances() == 2
    e.reset()
    assert e.stats.total_appearances() == 0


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

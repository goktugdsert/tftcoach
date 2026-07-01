"""
Global configuration. Single source of truth for tunable constants.

Everything here is resolution-INDEPENDENT where possible: the shop ROI is stored
as *normalized* fractions of the monitor (0.0-1.0) so the same config works on a
1080p Windows laptop and a Retina MacBook without edits. tools/calibrate_roi.py
writes the concrete fractions into roi_config.json; this file holds the defaults.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CHAMPION_DIR = DATA_DIR / "champions"          # face crops, per-set subfolders
META_COMPS_PATH = DATA_DIR / "meta_comps.json"  # written by Module 1, read by Module 3
ROI_CONFIG_PATH = ROOT / "roi_config.json"      # written by tools/calibrate_roi.py

CURRENT_SET = "s17"                              # art-asset subfolder (tools/extract_faces)
# Live matching uses SHOP-CARD crops harvested from real games (tools/harvest_shop),
# NOT art assets -- splash art does not feature-match the in-shop card portraits.
LIVE_TEMPLATE_SET = "s17_shop"

# --------------------------------------------------------------------------- #
# Capture / performance
# --------------------------------------------------------------------------- #
TARGET_FPS = 45          # 30-60 range; high enough to catch "Ghost Shops" mid-rolldown
MONITOR_INDEX = 1        # mss monitor index (1 = primary; 0 = the virtual "all monitors")
SHOP_SLOTS = 5           # TFT shop is always 5 slots

# --------------------------------------------------------------------------- #
# Matching thresholds (ORB/SIFT)
# --------------------------------------------------------------------------- #
# ORB feature budget per image. 200 is the sweet spot: enough to discriminate 66
# champions, few enough that FLANN matching stays well above the FPS target.
# (500 dropped live matching to ~9 FPS; 200 via FLANN runs >150 FPS.)
ORB_NFEATURES = 200
# Minimum "good" descriptor votes for a slot to be considered a confident hit.
MIN_MATCH_COUNT = 12
# Lowe's ratio-test threshold for filtering ambiguous descriptor matches.
LOWE_RATIO = 0.75
# Below this confidence a slot is treated as EMPTY rather than a wrong champion.
MIN_SLOT_CONFIDENCE = 0.20

# --------------------------------------------------------------------------- #
# "2/5 State Change" reroll rule (Module 2 spec)
# --------------------------------------------------------------------------- #
# A True Reroll requires at least this many slots to change to a NEW champion.
REROLL_MIN_CHANGED = 2
# If more than this many slots go empty in one frame, treat it as scouting/animation
# noise, NOT a reroll (prevents the "all slots empty" false positive).
SCOUTING_EMPTY_THRESHOLD = 4


# --------------------------------------------------------------------------- #
# Module 3: Decision Engine (Progressive Commit) tuning
# --------------------------------------------------------------------------- #
# Role weights: how strongly seeing a unit implies a comp. Item carriers matter
# most (they define the comp), early holders least.
ROLE_WEIGHT_CARRY = 3
ROLE_WEIGHT_CORE = 2
ROLE_WEIGHT_EARLY = 1

# Progressive Commit stage gates, measured in "observations" = non-empty shop
# slots accumulated into Shop Momentum across true rerolls.
SPONGE_OBSERVATIONS = 12       # below this: Stage 1, absorb everything, no ranking bias
SOFT_COMMIT_OBSERVATIONS = 24  # at/above this AND clear leader: Stage 3, prune archetypes
HARD_COMMIT_OBSERVATIONS = 36  # eligibility floor for Stage 4 lock

# Stage 3: eliminate any archetype whose evidence is below this fraction of the
# strongest archetype's evidence ("zero AD dropped -> drop AD comps").
ARCHETYPE_ELIMINATE_RATIO = 0.20
# Stage 4: hard-lock only when the leading comp's score is at least this multiple
# of the runner-up's score (prevents thrashing between two close comps).
HARD_COMMIT_MARGIN = 1.5

# --------------------------------------------------------------------------- #
# ROI: normalized shop region (fractions of the monitor bounding box)
# --------------------------------------------------------------------------- #
@dataclass
class ShopROI:
    """Shop UI region expressed as fractions of the captured monitor (0.0-1.0)."""

    left: float = 0.29     # ~ where the 5-slot shop strip begins horizontally
    top: float = 0.905     # bottom band of the screen
    width: float = 0.42    # spans the 5 shop cards
    height: float = 0.09   # the card height band (~1200x150 on a 2880-wide display)

    def to_pixels(self, mon_left: int, mon_top: int, mon_w: int, mon_h: int) -> dict:
        """Convert normalized ROI to an absolute mss-style {top,left,width,height} dict."""
        return {
            "left": int(mon_left + self.left * mon_w),
            "top": int(mon_top + self.top * mon_h),
            "width": int(self.width * mon_w),
            "height": int(self.height * mon_h),
        }


def load_roi() -> ShopROI:
    """Load calibrated ROI from disk, or fall back to the built-in defaults."""
    if ROI_CONFIG_PATH.exists():
        raw = json.loads(ROI_CONFIG_PATH.read_text(encoding="utf-8"))
        return ShopROI(**raw)
    return ShopROI()


def save_roi(roi: ShopROI) -> None:
    ROI_CONFIG_PATH.write_text(json.dumps(asdict(roi), indent=2), encoding="utf-8")

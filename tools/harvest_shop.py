"""
Shop-card template harvester.

Art assets (Data Dragon / CommunityDragon splashes) do NOT feature-match the live
in-shop card art -- proven at 4-5/12 good matches. Same-domain crops DO (5/5 @
conf 1.00). So the live template set is built from real shop-card crops captured
right off the screen, sliced by the calibrated ROI so they match exactly what the
sensor sees at runtime.

Usage (with the shop visible on screen):
    # capture now and label the 5 slots left->right:
    py -3 -m tools.harvest_shop fizz jax veigar mordekaiser gwen

    # capture unlabeled for inspection (writes to data/debug/harvest_slot_*.png):
    py -3 -m tools.harvest_shop

Labels must match the champion keys used in meta_comps.json / champions.json
(lowercase, no punctuation). Existing templates are overwritten so you can
re-harvest a cleaner crop any time. Templates land in data/champions/<LIVE_TEMPLATE_SET>/.
"""

from __future__ import annotations

import sys

import cv2

from config import CHAMPION_DIR, DATA_DIR, LIVE_TEMPLATE_SET, SHOP_SLOTS, load_roi
from vision.capture import ShopCapture


def main(argv: list[str]) -> int:
    labels = [a.strip().lower() for a in argv]
    if labels and len(labels) != SHOP_SLOTS:
        print(f"Provide exactly {SHOP_SLOTS} labels (or none to capture unlabeled). Got {len(labels)}.")
        return 1

    with ShopCapture(load_roi()) as cap:
        print(f"Capturing region: {cap.region}")
        frame = cap.grab()
        crops = cap.slot_crops(frame)

    if not labels:
        out = DATA_DIR / "debug"
        out.mkdir(parents=True, exist_ok=True)
        for i, crop in enumerate(crops):
            cv2.imwrite(str(out / f"harvest_slot_{i}.png"), crop)
        print(f"Wrote {SHOP_SLOTS} unlabeled crops to {out}. Rename+move them to "
              f"{CHAMPION_DIR / LIVE_TEMPLATE_SET} once identified.")
        return 0

    out = CHAMPION_DIR / LIVE_TEMPLATE_SET
    out.mkdir(parents=True, exist_ok=True)
    # Guard: a card crop rich enough to be a template has plenty of ORB features.
    # An empty slot or a wrong (dark) capture has almost none -- refuse to save it,
    # so we never poison the library with a blank template again.
    detector = cv2.ORB_create(nfeatures=200)
    MIN_FEATURES = 30

    saved = 0
    for label, crop in zip(labels, crops):
        if label in ("", "-", "empty", "skip"):
            continue  # allow skipping empty/unknown slots
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        kp = detector.detect(gray, None)
        if len(kp) < MIN_FEATURES:
            print(f"  ! SKIPPED {label}: only {len(kp)} features -- slot looks empty / "
                  "not a shop card. Is the shop actually on screen?")
            continue
        cv2.imwrite(str(out / f"{label}.png"), crop)
        saved += 1
        print(f"  saved {label}.png ({len(kp)} features)")

    total = len(list(out.glob("*.png")))
    print(f"\nSaved {saved} shop-card templates. Library now has {total} champions in {out}.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

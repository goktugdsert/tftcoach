"""
Crop + auto-label shop-card templates from full-screen screenshots.

Drop full-screen 1080p shop screenshots into data/uploads/ and run this. For each
image it applies the calibrated ROI, slices the 5 cards, OCRs each card's printed
name, snaps it to a known champion, and saves the crop into the live template set.
Same machinery as the video harvester -- just for still images.

Usage:
    py -3 -m tools.crop_uploads                 # fill only MISSING champions
    py -3 -m tools.crop_uploads --overwrite     # also replace existing templates
    py -3 -m tools.crop_uploads --dir some/dir  # custom source folder

By default existing (already-verified) templates are NOT overwritten, so a stray
screenshot can only ADD missing champions -- your good 54 stay untouched.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from config import (
    CHAMPION_DIR,
    CURRENT_SET,
    DATA_DIR,
    LIVE_TEMPLATE_SET,
    SHOP_SLOTS,
    load_roi,
)
from tools.auto_harvest import MIN_CARD_FEATURES, NameMatcher, _easyocr_reader, _name_strip

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def _crop_slots(img, roi):
    h, w = img.shape[:2]
    r = roi.to_pixels(0, 0, w, h)
    strip = img[r["top"]:r["top"] + r["height"], r["left"]:r["left"] + r["width"]]
    if strip.size == 0:
        return []
    sw = strip.shape[1] // SHOP_SLOTS
    return [strip[:, i * sw:(i + 1) * sw] for i in range(SHOP_SLOTS)]


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description="Crop + label templates from screenshots.")
    p.add_argument("--dir", default=str(DATA_DIR / "uploads"), help="source screenshots folder")
    p.add_argument("--overwrite", action="store_true", help="replace existing templates too")
    args = p.parse_args(argv)

    src = Path(args.dir)
    src.mkdir(parents=True, exist_ok=True)
    images = [f for f in sorted(src.iterdir()) if f.suffix.lower() in IMAGE_EXTS]
    if not images:
        print(f"No screenshots in {src}. Drop full-screen 1080p PNGs there and re-run.")
        return 1

    roi = load_roi()
    out_dir = CHAMPION_DIR / LIVE_TEMPLATE_SET
    out_dir.mkdir(parents=True, exist_ok=True)
    matcher = NameMatcher(CHAMPION_DIR / CURRENT_SET / "champions.json")
    detector = cv2.ORB_create(nfeatures=200)
    ocr = _easyocr_reader()
    existing = {f.stem for f in out_dir.glob("*.png")}

    added, updated, skipped, unreadable = [], [], [], 0
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  ! could not read {img_path.name}")
            continue
        for slot, card in enumerate(_crop_slots(img, roi)):
            gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
            if len(detector.detect(gray, None)) < MIN_CARD_FEATURES:
                continue  # empty slot
            key, score = matcher.match(ocr(_name_strip(card)))
            if key is None:
                unreadable += 1
                print(f"  ? {img_path.name} slot {slot}: name unreadable -- skipped")
                continue
            if key in existing and not args.overwrite:
                skipped.append(key)
                continue
            cv2.imwrite(str(out_dir / f"{key}.png"), card)
            (updated if key in existing else added).append(key)
            existing.add(key)
            print(f"  {img_path.name} slot {slot}: {key}  (score {score:.2f})")

    all_keys = set(NameMatcher(CHAMPION_DIR / CURRENT_SET / "champions.json")._lookup.values())
    missing = sorted(all_keys - existing)
    print(f"\nAdded {len(set(added))}, updated {len(set(updated))}, "
          f"skipped-existing {len(set(skipped))}, unreadable {unreadable}.")
    print(f"Library: {len(existing)}/{len(all_keys)} champions in {out_dir}")
    if missing:
        print(f"Still missing ({len(missing)}): {', '.join(missing)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

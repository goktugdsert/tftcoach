"""
Offline OCR auto-harvester -- builds the shop-card template library hands-free.

Reads a Set 17 gameplay VIDEO FILE frame by frame (NOT the live screen), finds the
shop, OCRs each card's printed name, snaps the read to the nearest of the 62 known
champions, and saves the card crop as a same-domain template. Because it reads a
file, there is no real-time pressure: it processes at its own pace and only needs
to see each champion once, so fast rolls in the footage are irrelevant.

OCR runs OFFLINE only; the live sensor never imports it and stays fast ORB.

Usage:
    pip install -r requirements-offline.txt
    py -3 -m tools.auto_harvest path/to/challenger_vod.mp4
    py -3 -m tools.auto_harvest vod.mp4 --interval 0.75 --debug

The name read is fuzzy-matched against champions.json, so minor OCR noise still
resolves to the right champion. Templates land in data/champions/<LIVE_TEMPLATE_SET>/.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

from config import CHAMPION_DIR, CURRENT_SET, LIVE_TEMPLATE_SET, SHOP_SLOTS, load_roi

# Where the champion NAME sits inside a slot crop (fractions of the crop).
# The name is bottom-left of the card; the cost coin is bottom-right -> exclude it.
NAME_TOP_FRAC = 0.80
NAME_LEFT_FRAC = 0.02
NAME_RIGHT_FRAC = 0.75
# Champion names are letters only. Constraining OCR to letters kills digit
# confusion ("Fi77" -> "Fizz") -- verified to lift 3/5 -> 5/5 on 1080p cards.
OCR_ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
OCR_UPSCALE = 5
# A real card crop has many features; an empty slot has almost none.
MIN_CARD_FEATURES = 30
# Fuzzy-match cutoff for snapping an OCR read to a known champion name.
FUZZY_CUTOFF = 0.6


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


class NameMatcher:
    """Snaps a noisy OCR string to one of the known Set 17 champion keys."""

    def __init__(self, manifest_path: Path):
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Build normalized-candidate -> champion key (from both key and display name).
        self._lookup: dict[str, str] = {}
        for key, meta in data.items():
            self._lookup[_norm(key)] = key
            disp = meta.get("display")
            if disp:
                self._lookup[_norm(disp)] = key
        self._candidates = list(self._lookup)

    def match(self, ocr_text: str) -> tuple[str | None, float]:
        q = _norm(ocr_text)
        if not q:
            return None, 0.0
        if q in self._lookup:                      # exact normalized hit
            return self._lookup[q], 1.0
        close = difflib.get_close_matches(q, self._candidates, n=1, cutoff=FUZZY_CUTOFF)
        if not close:
            return None, 0.0
        score = difflib.SequenceMatcher(None, q, close[0]).ratio()
        return self._lookup[close[0]], score


def _name_strip(card_bgr):
    h, w = card_bgr.shape[:2]
    y0 = int(h * NAME_TOP_FRAC)
    x0 = int(w * NAME_LEFT_FRAC)
    x1 = int(w * NAME_RIGHT_FRAC)
    return card_bgr[y0:h, x0:x1]


def _ahash(gray) -> int:
    """8x8 average hash -> 64-bit int, for cheap "did this slot change?" checks."""
    small = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA)
    return int((small > small.mean()).flatten().dot(1 << np.arange(64)))


def _hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


# A slot whose hash moved by more than this since we last OCR'd it is "new".
HASH_CHANGE_THRESHOLD = 8
# A champion must be OCR'd on at least this many DISTINCT shops before we trust
# the label. One-off OCR misreads (Ezreal->fiora, Gragas->rhaast) never repeat
# across independent shops, so this filters them out.
MIN_CONFIRMATIONS = 2


def _easyocr_reader():
    try:
        import easyocr  # heavy; offline only
    except ImportError as exc:
        raise SystemExit(
            "easyocr not installed. Run:  pip install -r requirements-offline.txt"
        ) from exc
    reader = easyocr.Reader(["en"], gpu=False, verbose=False)

    def ocr(img) -> str:
        # Grayscale + upscale + letter-only allowlist -> reliable on small text.
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        up = cv2.resize(gray, (gray.shape[1] * OCR_UPSCALE, gray.shape[0] * OCR_UPSCALE),
                        interpolation=cv2.INTER_CUBIC)
        res = reader.readtext(up, detail=0, allowlist=OCR_ALLOWLIST)
        return " ".join(res) if res else ""

    return ocr


def process_video(
    video_path: Path,
    ocr_fn,
    matcher: NameMatcher,
    interval_s: float = 1.0,
    debug: bool = False,
) -> dict[str, int]:
    """Scan a video, harvest one best template per champion. Returns {key: features}."""
    roi = load_roi()
    out_dir = CHAMPION_DIR / LIVE_TEMPLATE_SET
    out_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = CHAMPION_DIR.parent / "debug" / "auto_harvest"
    if debug:
        debug_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(fps * interval_s))
    detector = cv2.ORB_create(nfeatures=200)

    saved: dict[str, int] = {}                         # key -> feats of written crop
    votes: dict[str, int] = {}                         # key -> distinct-shop sightings
    best: dict[str, tuple[int, "np.ndarray"]] = {}     # key -> (feats, best crop so far)
    last_hash: list[int | None] = [None] * SHOP_SLOTS  # per-slot hash at last OCR
    state = (saved, votes, best)

    frame_idx = 0
    while True:
        ok = cap.grab()                    # decode without converting (cheap skip)
        if not ok:
            break
        if frame_idx % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                _process_frame(frame, roi, detector, ocr_fn, matcher, out_dir,
                               state, last_hash, debug, debug_dir, frame_idx)
        frame_idx += 1
    cap.release()
    return saved


def _process_frame(frame, roi, detector, ocr_fn, matcher, out_dir,
                   state, last_hash, debug, debug_dir, frame_idx) -> None:
    saved, votes, best = state
    h, w = frame.shape[:2]
    r = roi.to_pixels(0, 0, w, h)
    strip = frame[r["top"]:r["top"] + r["height"], r["left"]:r["left"] + r["width"]]
    if strip.size == 0:
        return
    slot_w = strip.shape[1] // SHOP_SLOTS
    voted_this_frame: set[str] = set()  # count at most one vote per champion per shop
    for i in range(SHOP_SLOTS):
        card = strip[:, i * slot_w:(i + 1) * slot_w]
        gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)

        # Change-gate: skip OCR if this slot hasn't changed since we last read it.
        h_now = _ahash(gray)
        if last_hash[i] is not None and _hamming(h_now, last_hash[i]) <= HASH_CHANGE_THRESHOLD:
            continue
        last_hash[i] = h_now

        feats = len(detector.detect(gray, None))
        if feats < MIN_CARD_FEATURES:
            continue  # empty slot
        text = ocr_fn(_name_strip(card))
        key, score = matcher.match(text)
        if key is None:
            continue

        # Vote at most once per shop (frame), and remember the best crop.
        if key not in voted_this_frame:
            votes[key] = votes.get(key, 0) + 1
            voted_this_frame.add(key)
        if key not in best or feats > best[key][0]:
            best[key] = (feats, card.copy())

        # Only commit once confirmed across MIN_CONFIRMATIONS distinct shops.
        if votes[key] < MIN_CONFIRMATIONS:
            continue
        bfeats, bcrop = best[key]
        if bfeats > saved.get(key, 0):
            cv2.imwrite(str(out_dir / f"{key}.png"), bcrop)
            newly = key not in saved
            saved[key] = bfeats
            if newly:
                print(f"  [{frame_idx:6d}] {key:14s} confirmed ({votes[key]} shops, {bfeats} feat)")
            if debug:
                cv2.imwrite(str(debug_dir / f"{key}_name.png"), _name_strip(bcrop))


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description="Offline OCR shop-card harvester.")
    p.add_argument("video", help="path to a Set 17 gameplay .mp4")
    p.add_argument("--interval", type=float, default=1.0, help="seconds between sampled frames")
    p.add_argument("--debug", action="store_true", help="dump OCR name-strip crops")
    args = p.parse_args(argv)

    matcher = NameMatcher(CHAMPION_DIR / CURRENT_SET / "champions.json")
    print(f"Known champions: {len(set(matcher._lookup.values()))}. Reading {args.video} ...")
    ocr = _easyocr_reader()
    saved = process_video(Path(args.video), ocr, matcher, args.interval, args.debug)

    all_keys = set(matcher._lookup.values())
    missing = sorted(all_keys - set(saved))
    print(f"\nHarvested {len(saved)}/{len(all_keys)} champions -> {CHAMPION_DIR / LIVE_TEMPLATE_SET}")
    if missing:
        print(f"Still missing ({len(missing)}): {', '.join(missing)}")
        print("Run again on more footage to fill these in.")

    dups = _find_duplicates(CHAMPION_DIR / LIVE_TEMPLATE_SET)
    if dups:
        print("\nWARNING -- near-identical templates (possible mislabels, verify these):")
        for a, b, n in dups:
            print(f"  {a} <-> {b}  ({n} matching features)")
    return 0


def _find_duplicates(folder: Path, threshold: int = 25) -> list[tuple[str, str, int]]:
    """Flag template pairs with near-identical art -> the same card under two names."""
    orb = cv2.ORB_create(nfeatures=200)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    des: dict[str, "np.ndarray"] = {}
    for f in sorted(folder.glob("*.png")):
        gray = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        des[f.stem] = orb.detectAndCompute(gray, None)[1] if gray is not None else None
    names = list(des)
    out: list[tuple[str, str, int]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = des[names[i]], des[names[j]]
            if a is None or b is None:
                continue
            good = sum(1 for pr in bf.knnMatch(a, b, k=2)
                       if len(pr) == 2 and pr[0].distance < 0.75 * pr[1].distance)
            if good >= threshold:
                out.append((names[i], names[j], good))
    return out


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

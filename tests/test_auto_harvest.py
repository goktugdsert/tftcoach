"""
Tests for the OCR harvester's name-matching (the accuracy-critical, OCR-free part).
Also exercises the frame-processing pipeline with a FAKE ocr function, so no
easyocr / video is required.

    py -3 tests/test_auto_harvest.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import CHAMPION_DIR, CURRENT_SET
from tools.auto_harvest import NameMatcher

MANIFEST = CHAMPION_DIR / CURRENT_SET / "champions.json"


def _matcher() -> NameMatcher:
    return NameMatcher(MANIFEST)


def test_exact_names_resolve():
    m = _matcher()
    for text, expect in [("Fizz", "fizz"), ("Jax", "jax"), ("Veigar", "veigar"),
                         ("Mordekaiser", "mordekaiser"), ("Gwen", "gwen")]:
        key, score = m.match(text)
        assert key == expect, f"{text} -> {key}"
        assert score == 1.0


def test_multiword_display_names():
    m = _matcher()
    key, _ = m.match("Miss Fortune")
    assert key == "missfortune"


def test_noisy_ocr_snaps_to_nearest():
    """Simulate OCR errors -> fuzzy match should still land the champion."""
    m = _matcher()
    cases = [("M0rdekaiser", "mordekaiser"), ("Veigarr", "veigar"), ("jinnx", "jinx")]
    for noisy, expect in cases:
        key, score = m.match(noisy)
        assert key == expect, f"{noisy} -> {key} (score {score:.2f})"


def test_garbage_returns_none():
    m = _matcher()
    key, score = m.match("xzqwv")
    assert key is None


def test_empty_returns_none():
    m = _matcher()
    assert m.match("")[0] is None


def test_process_frame_labels_and_saves(tmp_path=None):
    """End-to-end frame processing with a fake OCR and a synthetic feature-rich frame."""
    import tools.auto_harvest as ah
    import cv2

    m = _matcher()
    roi = ah.load_roi()
    detector = cv2.ORB_create(nfeatures=200)

    # Two DISTINCT feature-rich 1080p frames (confirmation needs 2 distinct shops).
    rng = np.random.default_rng(0)
    frame_a = rng.integers(0, 255, (1080, 1920, 3), dtype=np.uint8)
    frame_b = rng.integers(0, 255, (1080, 1920, 3), dtype=np.uint8)

    # Fake OCR: return a fixed champion name regardless of input.
    def fake_ocr(_img):
        return "Gwen"

    out_dir = CHAMPION_DIR / "_autotest"
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.glob("*"):
        f.unlink()
    saved: dict[str, int] = {}
    state = (saved, {}, {})
    last_hash = [None] * 5
    # First shop: votes=1, not yet committed. Second distinct shop: confirmed.
    ah._process_frame(frame_a, roi, detector, fake_ocr, m, out_dir, state, last_hash, False, out_dir, 0)
    assert "gwen" not in saved, "should not commit on a single sighting"
    ah._process_frame(frame_b, roi, detector, fake_ocr, m, out_dir, state, last_hash, False, out_dir, 1)
    assert "gwen" in saved, "expected gwen confirmed after 2 distinct shops"
    # cleanup
    for f in out_dir.glob("*"):
        f.unlink()
    out_dir.rmdir()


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

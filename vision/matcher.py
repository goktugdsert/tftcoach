"""
Champion face recognition via a single FLANN index + descriptor voting.

Why not brute-force one-vs-all? Matching each of 5 slots against 66 templates
separately costs ~108 ms/frame (~9 FPS) -- it misses fast rolldowns. Instead we
concatenate every template's descriptors into ONE searchable index and label each
row with its champion. A slot is classified by querying the index once and having
its descriptors *vote* for the champion they land nearest to. That is ~6 ms/frame
(>150 FPS) on the same hardware, comfortably above the capture target.

ORB uses a FLANN-LSH index (binary Hamming descriptors); SIFT uses FLANN-KDTree
(float L2). Returned per slot: (champion_name | None, confidence 0.0-1.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from config import (
    CHAMPION_DIR,
    LIVE_TEMPLATE_SET,
    LOWE_RATIO,
    MIN_MATCH_COUNT,
    MIN_SLOT_CONFIDENCE,
    ORB_NFEATURES,
)


@dataclass
class SlotMatch:
    name: str | None
    confidence: float

    @property
    def is_empty(self) -> bool:
        return self.name is None


class ChampionMatcher:
    def __init__(self, algorithm: str = "ORB", set_name: str = LIVE_TEMPLATE_SET):
        self.algorithm = algorithm.upper()
        if self.algorithm == "ORB":
            self._detector = cv2.ORB_create(nfeatures=ORB_NFEATURES)
            # FLANN-LSH for binary descriptors.
            index_params = dict(algorithm=6, table_number=6, key_size=12, multi_probe_level=1)
        elif self.algorithm == "SIFT":
            self._detector = cv2.SIFT_create()
            index_params = dict(algorithm=1, trees=5)  # KDTree for float descriptors
        else:
            raise ValueError(f"Unknown algorithm: {algorithm!r} (use 'ORB' or 'SIFT')")

        self._flann = cv2.FlannBasedMatcher(index_params, dict(checks=32))
        self._names: list[str] = []            # champion index -> name
        self._labels: np.ndarray = np.empty(0)  # descriptor row -> champion index
        self._load_templates(CHAMPION_DIR / set_name)

    # ------------------------------------------------------------------ #
    def _load_templates(self, folder: Path) -> None:
        if not folder.exists():
            raise FileNotFoundError(
                f"Champion template folder not found: {folder}\n"
                "Populate it with tools/extract_faces.py (Data Dragon crops)."
            )
        db_chunks: list[np.ndarray] = []
        labels: list[int] = []
        for img_path in sorted(folder.glob("*.png")):
            gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            _, des = self._detector.detectAndCompute(gray, None)
            if des is None or len(des) == 0:
                continue
            idx = len(self._names)
            self._names.append(img_path.stem)
            db_chunks.append(des)
            labels.extend([idx] * len(des))

        if not db_chunks:
            raise RuntimeError(f"No usable champion templates loaded from {folder}")

        db = np.vstack(db_chunks)
        # FLANN-LSH needs uint8; KDTree (SIFT) needs float32.
        db = db.astype(np.uint8 if self.algorithm == "ORB" else np.float32)
        self._labels = np.asarray(labels, dtype=np.int32)
        self._flann.add([db])
        self._flann.train()

    @property
    def loaded_count(self) -> int:
        return len(self._names)

    # ------------------------------------------------------------------ #
    def match_slot(self, slot_bgr: np.ndarray) -> SlotMatch:
        """Classify a single slot crop by descriptor voting against the index."""
        gray = cv2.cvtColor(slot_bgr, cv2.COLOR_BGR2GRAY)
        _, des = self._detector.detectAndCompute(gray, None)
        if des is None or len(des) < 2:
            return SlotMatch(None, 0.0)
        des = des.astype(np.uint8 if self.algorithm == "ORB" else np.float32)

        try:
            knn = self._flann.knnMatch(des, k=2)
        except cv2.error:
            return SlotMatch(None, 0.0)

        # Each descriptor whose nearest neighbor clearly beats its 2nd nearest
        # votes for the champion that owns that nearest row.
        votes = np.zeros(len(self._names), dtype=np.int32)
        for pair in knn:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < LOWE_RATIO * n.distance:
                votes[self._labels[m.trainIdx]] += 1

        best_idx = int(votes.argmax())
        best_votes = int(votes[best_idx])
        confidence = min(best_votes / (MIN_MATCH_COUNT * 2.0), 1.0)
        if best_votes < MIN_MATCH_COUNT or confidence < MIN_SLOT_CONFIDENCE:
            return SlotMatch(None, confidence)
        return SlotMatch(self._names[best_idx], confidence)

    def scan_shop(self, slot_crops: list[np.ndarray]) -> list[SlotMatch]:
        """Match all 5 slots. Returns a list of SlotMatch aligned to slot order."""
        return [self.match_slot(crop) for crop in slot_crops]

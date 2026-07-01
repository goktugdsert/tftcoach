"""
Champion face-template builder (populates data/champions/<set>/).

Pulls TFT champion portraits from Riot's public Data Dragon CDN -- cross-platform,
no API key required -- and saves normalized, matcher-ready PNG crops. The vision
matcher (vision/matcher.py) loads whatever this writes; filenames become the
champion identifiers used everywhere downstream (meta_comps.json, Shop Momentum).

Usage:
    python -m tools.extract_faces                 # latest patch, CURRENT_SET
    python -m tools.extract_faces --set s14
    python -m tools.extract_faces --version 15.13.1 --set s14

Data Dragon layout used:
    versions:   https://ddragon.leagueoflegends.com/api/versions.json
    champ data: .../cdn/<ver>/data/en_US/tft-champion.json
    portraits:  .../cdn/<ver>/img/tft-champion/<image.full>
"""

from __future__ import annotations

import argparse
import json
import re
import sys

import cv2
import numpy as np
import requests

from config import CHAMPION_DIR, CURRENT_SET

CDN = "https://ddragon.leagueoflegends.com"

# Non-shop units Data Dragon lists alongside real champions. They must be excluded
# from the template DB: near-duplicates (e.g. a trait clone of a champion) break
# the ratio test for BOTH the clone and the original via mutual suppression.
JUNK_NAME_PATTERNS = ("clone", "minion", "fakeunit", "enemy", "target", "dummy", "summon")
# Standardize on a square portrait; ORB/SIFT are scale-tolerant but consistent
# sizing keeps confidence scores comparable across the template set.
TEMPLATE_SIZE = 128


def latest_version() -> str:
    r = requests.get(f"{CDN}/api/versions.json", timeout=15)
    r.raise_for_status()
    return r.json()[0]


def set_number(set_name: str) -> str:
    """'s17' -> '17'."""
    m = re.fullmatch(r"s(\d+)", set_name.lower())
    if not m:
        raise ValueError(f"Set must look like 's17', got {set_name!r}")
    return m.group(1)


def set_segment(set_name: str) -> str:
    """'s17' -> 'TFTSet17' (the path segment used to filter tft-champion.json)."""
    return f"TFTSet{set_number(set_name)}"


def id_prefix(set_name: str) -> str:
    """'s17' -> 'TFT17_' (the champion-id prefix within that set's entries)."""
    return f"TFT{set_number(set_name)}_"


def normalize_name(champ_id: str, prefix: str) -> str:
    """'TFT14_Ahri' -> 'ahri'. Lowercased, alnum only -> stable file stem/key."""
    core = champ_id[len(prefix):] if champ_id.startswith(prefix) else champ_id
    return re.sub(r"[^a-z0-9]", "", core.lower())


def fetch_champion_data(version: str) -> dict:
    url = f"{CDN}/cdn/{version}/data/en_US/tft-champion.json"
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    return r.json().get("data", {})


def download_portrait(version: str, image_full: str, session: requests.Session) -> np.ndarray | None:
    url = f"{CDN}/cdn/{version}/img/tft-champion/{image_full}"
    resp = session.get(url, timeout=20)
    if resp.status_code != 200 or not resp.content:
        return None
    arr = np.frombuffer(resp.content, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def main() -> int:
    parser = argparse.ArgumentParser(description="Build champion face templates from Data Dragon.")
    parser.add_argument("--set", default=CURRENT_SET, help="e.g. s14")
    parser.add_argument("--version", default=None, help="Data Dragon version; default = latest")
    args = parser.parse_args()

    try:
        segment = set_segment(args.set)   # e.g. 'TFTSet17'
        prefix = id_prefix(args.set)      # e.g. 'TFT17_'
    except ValueError as e:
        print(e)
        return 1

    version = args.version or latest_version()
    print(f"Data Dragon version: {version}  |  filtering /Sets/{segment}/")

    out_dir = CHAMPION_DIR / args.set
    out_dir.mkdir(parents=True, exist_ok=True)

    data = fetch_champion_data(version)
    session = requests.Session()

    # champions.json manifest: name -> {cost, display}. Module 3's Sponge Mode
    # keys off cost (1-/2-cost recording), so we persist it alongside the crops.
    manifest: dict[str, dict] = {}

    saved, skipped = 0, 0
    for key, entry in sorted(data.items()):
        # Data Dragon buries the set inside the map path, not the id -> filter on it.
        if f"/Sets/{segment}/" not in key:
            continue
        champ_id = entry.get("id", "")
        image_full = entry.get("image", {}).get("full")
        name = normalize_name(champ_id, prefix)

        # Filter non-shop units: cost 0 (dummies/enemies) and known junk patterns.
        cost = entry.get("cost")
        if not image_full or cost in (None, 0) or any(j in name for j in JUNK_NAME_PATTERNS):
            skipped += 1
            continue

        img = download_portrait(version, image_full, session)
        if img is None:
            print(f"  ! failed portrait: {champ_id}")
            skipped += 1
            continue

        img = cv2.resize(img, (TEMPLATE_SIZE, TEMPLATE_SIZE), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out_dir / f"{name}.png"), img)
        manifest[name] = {"cost": cost, "display": entry.get("name")}
        saved += 1

    (out_dir / "champions.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\nSaved {saved} champion templates + champions.json to {out_dir}  (skipped {skipped}).")
    if saved == 0:
        print(f"Nothing saved -- no entries matched /Sets/{segment}/ on version {version}.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

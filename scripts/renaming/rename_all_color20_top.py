"""Safely rename all newly captured color20 top photos at once.

Uses the existing CSV maps and exactly the same card_NNN_top_h01_s01.png
naming convention as green20. Green originals are intentionally excluded.

DRY RUN (default):
  uv run --no-sync python scripts/renaming/rename_all_color20_top.py
APPLY after verifying all 80 mappings:
  uv run --no-sync python scripts/renaming/rename_all_color20_top.py --apply

Requires 20 karuta_1..karuta_20 photos per color, in CSV group order.
Preflights ALL four colors before renaming any files.
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COLORS = ("blue", "pink", "yellow", "orange")
EXTS = {".png", ".jpg", ".jpeg"}


def plan_for_color(color: str, height: str, session: str, split: str):
    folder = ROOT / "data" / "raw" / f"{color}20" / split / "single" / "top" / f"{height}_{session}"
    metadata = ROOT / "data" / "metadata" / f"{color}20_cards.csv"
    if not folder.is_dir():
        raise FileNotFoundError(f"{color}: Image folder not found: {folder}")
    if not metadata.is_file():
        raise FileNotFoundError(f"{color}: Metadata CSV not found: {metadata}")

    with metadata.open(encoding="utf-8-sig", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda row: row["group_id"])
    ids = [int(row["card_id"]) for row in rows]
    if len(ids) != 20 or len(set(ids)) != 20 or any(not 1 <= cid <= 100 for cid in ids):
        raise ValueError(f"{color}: Need 20 unique card IDs in 1..100")

    photos = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTS]
    numbered = {}
    for photo in photos:
        match = re.fullmatch(r"karuta_(\d+)\.(png|jpe?g)", photo.name, re.I)
        if not match:
            raise ValueError(f"{color}: Unexpected photo: {photo.name}; expect karuta_1.png .. karuta_20.png")
        number = int(match.group(1))
        if number in numbered:
            raise ValueError(f"{color}: Duplicate photo number {number}")
        numbered[number] = photo
    if set(numbered) != set(range(1, 21)):
        raise ValueError(f"{color}: Expected karuta_1..karuta_20, found {sorted(numbered)}")

    changes = []
    for i, row in enumerate(rows, start=1):
        source = numbered[i]
        dst = folder / f"card_{int(row['card_id']):03d}_top_{height}_{session}{source.suffix.lower()}"
        if dst.exists():
            raise FileExistsError(f"{color}: Destination already exists: {dst}")
        changes.append((source, dst, row))
    return changes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--height", choices=("h01", "h02", "h03"), default="h01")
    ap.add_argument("--session", default="s01")
    ap.add_argument("--split", choices=("train", "val", "test"), default="train")
    ap.add_argument("--apply", action="store_true", help="Rename after reviewing ALL 80 mappings")
    args = ap.parse_args()
    if not re.fullmatch(r"s\d{2}", args.session):
        ap.error("--session must look like s01")
    plans = {}
    for color in COLORS:
        plans[color] = plan_for_color(color, args.height, args.session, args.split)
    ids = [int(row["card_id"]) for color in COLORS for _, _, row in plans[color]]
    if len(set(ids)) != 80:
        raise ValueError("The four color CSVs contain repeated card IDs")
    for color in COLORS:
        print(f"\n===== {color.upper()} (20 cards) =====")
        for source, dst, row in plans[color]:
            print(f"{row['group_id']}: {source.name} -> {dst.name}  ({row['decision_prefix']})")
    print("\nAll 80 source images and destinations validated.")
    print("CHECK: Are karuta_1..20 in EXACT CSV group order for every color?")
    if not args.apply:
        print("DRY RUN ONLY; no images renamed. Use --apply after checking the output.")
        return
    renamed = []
    try:
        for color in COLORS:
            for source, dest, _ in plans[color]:
                source.rename(dest)
                renamed.append((source, dest))
    except Exception:
        # Restore the original names where possible if a later rename fails.
        for source, dest in reversed(renamed):
            if dest.exists() and not source.exists():
                dest.rename(source)
        raise
    print("\nDONE: Renamed 80 images across blue/pink/yellow/orange. Green20 left unchanged.")


if __name__ == "__main__":
    main()

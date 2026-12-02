"""Rename karuta_1.png etc. to two_1.png / three_1.png for per-color Val.

Default dry-run for blue/pink/yellow/orange. Each color has 20 two-card
and 20 three-card photographs in its own folder:
  data/raw/{color}20/val/multi/{two_cards,three_cards}/karuta_1.png .. karuta_20.png
Never modifies green20 existing Val. Add --color green only when explicitly
capturing a NEW green session in otherwise empty output directories.

Run:
  uv run --no-sync python scripts/renaming/rename_color20_multi_val.py
  uv run --no-sync python scripts/renaming/rename_color20_multi_val.py --apply
  uv run --no-sync python scripts/renaming/rename_color20_multi_val.py --color blue --apply

IMPORTANT: For subsequent annotation record each picture's left-to-right
card IDs in a metadata CSV. A filename alone cannot infer card IDs.
"""
from __future__ import annotations
import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COLORS = ("green", "blue", "pink", "yellow", "orange")
KINDS = (("two_cards", "two"), ("three_cards", "three"))
EXTS = (".png", ".jpg", ".jpeg")


def plan_color(color, expected):
    plans = []
    for folder_name, stem in KINDS:
        directory = ROOT / "data/raw" / (color + "20") / "val/multi" / folder_name
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        numbered = {}
        for item in directory.iterdir():
            if not item.is_file() or item.suffix.lower() not in EXTS:
                continue
            m = re.fullmatch(r"karuta_(\d+)\.(png|jpe?g)", item.name, re.I)
            if not m:
                raise ValueError(f"Unexpected image in {directory}: {item.name}")
            num = int(m.group(1))
            if num in numbered:
                raise ValueError(f"Duplicate photo number in {directory}: {num}")
            numbered[num] = item
        if set(numbered) != set(range(1, expected + 1)):
            raise ValueError(f"{directory}: Expected karuta_1..karuta_{expected}, found {sorted(numbered)}")
        for num in range(1, expected + 1):
            src = numbered[num]
            dst = directory / f"{stem}_{num}{src.suffix.lower()}"
            if dst.exists():
                raise FileExistsError(f"Output already exists: {dst}")
            plans.append((src, dst))
    return plans


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--color", choices=COLORS + ("all",), default="all",
                    help="Default all = blue, pink, yellow, orange (existing green excluded)")
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    if args.count <= 0:
        ap.error("--count must be positive")
    targets = ("blue", "pink", "yellow", "orange") if args.color == "all" else (args.color,)
    plans = []
    for color in targets:
        current = plan_color(color, args.count)
        plans.extend(current)
        print(f"\n{color}20: {len(current)} photos:")
        for src, dest in current:
            print(f"  {src.name} -> {dest.name}  [{src.parent.name}]")
    print(f"\nValidated {len(plans)} photos. Source images are unchanged.")
    if not args.apply:
        print("DRY RUN ONLY. Use --apply after checking image ordering.")
        return
    renamed = []
    try:
        for src, dest in plans:
            src.rename(dest)
            renamed.append((src, dest))
    except Exception:
        for src, dest in reversed(renamed):
            if dest.exists() and not src.exists():
                dest.rename(src)
        raise
    print(f"RENAMED: {len(renamed)} images; no other folders modified.")


if __name__ == "__main__":
    main()

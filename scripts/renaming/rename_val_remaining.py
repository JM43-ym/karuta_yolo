"""Safely rename ONLY remaining karuta_N images in per-color Val folders.

Scans five colors x three Val types (single, two_cards, three_cards).
Already named files are untouched. If both original and target are found,
mark CONFLICT and do not change either. Default is DRY RUN.

Commands:
  uv run --no-sync python scripts/renaming/rename_val_remaining.py
  uv run --no-sync python scripts/renaming/rename_val_remaining.py --apply
  uv run --no-sync python scripts/renaming/rename_val_remaining.py --color blue20
  uv run --no-sync python scripts/renaming/rename_val_remaining.py --type three

Capture folder order must be the metadata group_id order for single cards.
For multiple cards, filenames use two_N / three_N. Their card ID order is
maintained separately in data/metadata/{color}20_val_layouts.csv.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COLORS = ("green20", "blue20", "pink20", "yellow20", "orange20")
KINDS = ("single", "two", "three")
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}
RAW_PATTERN = re.compile(r"karuta_(\d+)", re.IGNORECASE)


def folder_for(color: str, kind: str) -> Path:
    root = ROOT / "data/raw" / color / "val"
    return {
        "single": root / "single/top/h03_s02",
        "two": root / "multi/two_cards",
        "three": root / "multi/three_cards",
    }[kind]


def single_ids(color: str) -> list[int]:
    file = ROOT / "data/metadata" / f"{color}_cards.csv"
    if not file.is_file():
        raise FileNotFoundError(file)
    with file.open(encoding="utf-8-sig", newline="") as f:
        data = sorted(csv.DictReader(f), key=lambda row: row["group_id"])
    ids = [int(row["card_id"]) for row in data]
    if len(data) != 20 or len(set(ids)) != 20 or any(not 1 <= x <= 100 for x in ids):
        raise ValueError(f"Expected exactly 20 unique valid card IDs: {file}")
    return ids


def renamed_stem(kind: str, index: int, ids: list[int]) -> str:
    if kind == "single":
        return f"card_{ids[index - 1]:03d}_top_h03_s02"
    return f"{kind}_{index}"


def plan_one(folder: Path, kind: str, color: str, ids: list[int]):
    if not folder.is_dir():
        return [], [], [(str(folder), "フォルダなし")], [], 0, []

    files = sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS),
        key=lambda p: p.name.lower(),
    )
    by_stem: dict[str, list[Path]] = {}
    for p in files:
        by_stem.setdefault(p.stem.lower(), []).append(p)

    changes = []
    existing = []
    conflicts = []
    missing = []
    for index in range(1, 21):
        source = by_stem.get(f"karuta_{index}", [])
        stem = renamed_stem(kind, index, ids)
        finished = by_stem.get(stem.lower(), [])
        if len(source) > 1 or len(finished) > 1:
            conflicts.append((f"{color}/{kind} #{index}", "同じ番号に複数の画像があります"))
        elif source and finished:
            conflicts.append((str(source[0]), f"既存の{finished[0].name}と重複。両方保持"))
        elif finished:
            existing.append(finished[0])
        elif source:
            src = source[0]
            dst = folder / (stem + src.suffix.lower())
            if dst.exists():
                conflicts.append((str(src), f"保存先が存在: {dst.name}"))
            else:
                changes.append((src, dst))
        else:
            missing.append(index)

    recognized = set()
    for index in range(1, 21):
        recognized.add(f"karuta_{index}")
        recognized.add(renamed_stem(kind, index, ids).lower())
    unexpected = [p.name for p in files if p.stem.lower() not in recognized]
    return changes, existing, conflicts, missing, len(unexpected), unexpected


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apply", action="store_true",
                    help="Apply ONLY safe non-colliding changes after inspecting dry-run")
    ap.add_argument("--color", choices=("all",) + COLORS, default="all")
    ap.add_argument("--type", choices=("all",) + KINDS, default="all")
    args = ap.parse_args()

    colors = COLORS if args.color == "all" else (args.color,)
    kinds = KINDS if args.type == "all" else (args.type,)
    planned: list[tuple[Path, Path]] = []
    existing_count = 0
    conflict_count = 0
    missing_count = 0
    print("=== Val画像のリネーム確認（すでに変更済みの画像は保護） ===")
    for color in colors:
        ids = single_ids(color)
        for kind in kinds:
            folder = folder_for(color, kind)
            # A missing folder is okay: may simply not have been photographed.
            if not folder.is_dir():
                print(f"\n[未作成] {folder.relative_to(ROOT)}")
                continue
            changes, existing, conflicts, missing, extra_count, extras = plan_one(
                folder, kind, color, ids
            )
            planned.extend(changes)
            existing_count += len(existing)
            conflict_count += len(conflicts)
            missing_count += len(missing)
            print(f"\n[{color} / {kind}] 変更予定 {len(changes)} / 変更済 {len(existing)} "
                  f"/ 衝突 {len(conflicts)} / 未撮影 {len(missing)}")
            for src, dst in changes:
                print(f"  RENAME  {src.name} -> {dst.name}")
            for src, reason in conflicts:
                print(f"  CONFLICT  {src}: {reason}")
            if extras:
                print(f"  その他の画像 {extra_count}件（変更対象外）: {', '.join(extras[:12])}")
            if missing:
                print(f"  未撮影または未確認の番号: {missing}")

    print(f"\n合計：変更予定={len(planned)}, 変更済={existing_count}, "
          f"要確認={conflict_count}, 未撮影={missing_count}")
    if not args.apply:
        print("DRY RUN: ファイルは変更していません。確認後 --apply を付けて実行。")
        return

    if conflict_count:
        print("NOTE: 競合ファイルは一切操作せず、安全な変更対象のみ処理します。")
    completed = []
    try:
        for src, dst in planned:
            # Never overwrite the final output, including destination of a different extension.
            if dst.exists() or any(
                p.is_file() and p.stem.lower() == dst.stem.lower()
                and p.suffix.lower() in EXTENSIONS for p in dst.parent.iterdir()
            ):
                print(f"SKIP (destination appeared): {src}")
                continue
            if not src.is_file():
                print(f"SKIP (source vanished): {src}")
                continue
            # On Windows, os.rename fails rather than replacing an existing destination.
            os.rename(src, dst)
            completed.append((src, dst))
    except Exception:
        print("処理途中でエラーが起きました。済んだ変更の戻しを試みます。")
        for src, dst in reversed(completed):
            if dst.exists() and not src.exists():
                try:
                    os.rename(dst, src)
                except OSError as exc:
                    print(f"手動確認が必要: {dst}: {exc}")
        raise

    print(f"完了：{len(completed)}枚をリネーム。変更済画像・撮影元のその他のファイルは保持しました。")


if __name__ == "__main__":
    main()

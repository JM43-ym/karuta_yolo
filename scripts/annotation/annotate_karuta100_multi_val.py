"""Auto-annotate per-color 2/3-card validation photos for YOLO 100 classes.

Uses left-to-right ID maps recorded by the Val capture GUI.
Labels use global class_id=card_id-1, including GREEN (not green-local IDs).
Never touches raw images or overwrites an existing output directory.

Dry-run (default):
 uv run --no-sync python scripts/annotation/annotate_karuta100_multi_val.py --color blue20
Generate:
 uv run --no-sync python scripts/annotation/annotate_karuta100_multi_val.py --color blue20 --build
Check ALL previews, correct any failures and verify all ID assignments.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import cv2
import numpy as np

from annotation.auto_annotate import make_annotation, read_image, save_image
from annotation.annotate_multi_val import locate

ROOT = Path(__file__).resolve().parents[2]
COLORS = ("green20", "blue20", "pink20", "yellow20", "orange20")
FILENAME = re.compile(r"^(two|three)_(\d+)\.(png|jpg|jpeg)$", re.IGNORECASE)


def mapping(color: str):
    p = ROOT / "data/metadata" / f"{color}_val_layouts.csv"
    if not p.is_file():
        raise FileNotFoundError(
            f"札番号CSVがありません: {p}\n"
            "撮影GUIで札番号を保存するか、元のExcel表からCSVを作成してください。"
        )
    card_map = ROOT / "data/metadata" / f"{color}_cards.csv"
    with card_map.open(encoding="utf-8-sig", newline="") as f:
        accepted = {int(row["card_id"]) for row in csv.DictReader(f)}
    if len(accepted) != 20:
        raise ValueError(f"色別の札番号が20個ではありません: {card_map}")
    with p.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    found = {}
    for row in rows:
        filename = row.get("filename", "")
        match = FILENAME.fullmatch(filename)
        if not match:
            raise ValueError(f"CSVファイル名の形式が不正: {filename}")
        kind = match.group(1).lower()
        n = int(match.group(2))
        if n not in range(1, 21):
            raise ValueError(f"撮影番号は1～20です: {filename}")
        key = (kind, n)
        if key in found:
            raise ValueError(f"CSVで撮影番号が重複: {filename}")
        try:
            ids = tuple(int(x.strip()) for x in row["card_ids_left_to_right"].split(";"))
        except (KeyError, ValueError) as exc:
            raise ValueError(f"札番号を解析できません: {filename}") from exc
        if len(ids) != (2 if kind == "two" else 3):
            raise ValueError(f"札枚数が一致しません: {filename}: {ids}")
        if len(set(ids)) != len(ids) or not set(ids).issubset(accepted):
            raise ValueError(f"札番号の重複または色違い: {filename}: {ids}")
        found[key] = (filename, ids)
    missing = [(kind, n) for kind in ("two", "three") for n in range(1, 21)
               if (kind, n) not in found]
    if missing:
        raise ValueError(f"札番号CSVに未記録の行があります: {missing}")
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--color", required=True, choices=COLORS)
    ap.add_argument("--build", action="store_true", help="Write labels and previews after dry-run")
    ap.add_argument("--border-width", type=float, default=0.10)
    ap.add_argument("--border-height", type=float, default=0.06)
    args = ap.parse_args()
    if not 0 <= args.border_width <= .30 or not 0 <= args.border_height <= .30:
        ap.error("border expansion fractions must be within 0..0.30")

    records = mapping(args.color)
    root = ROOT / "data/raw" / args.color / "val/multi"
    output = ROOT / "data/annotations" / args.color / (
        f"{args.color}_h03_multi_val_100class"
    )
    plan = []
    for kind in ("two", "three"):
        directory = root / (kind + "_cards")
        if not directory.is_dir():
            ap.error(f"撮影フォルダがありません: {directory}")
        for n in range(1, 21):
            filename, ids = records[(kind, n)]
            photo = directory / filename
            if not photo.is_file():
                ap.error(f"撮影画像がありません: {photo}")
            # Confirm no unexpected simultaneous unrenamed original.
            if any((directory / f"karuta_{n}{ext}").exists()
                   for ext in (".png", ".jpg", ".jpeg")):
                ap.error(f"未リネーム画像があります（重複の可能性）: {directory}/karuta_{n}.*")
            plan.append((photo, ids))
    print(f"{args.color}: 2札20枚 + 3札20枚 = {len(plan)}画像")
    print("ラベルは100クラスID（札番号-1）で作成します。")
    for photo, ids in plan:
        print(f"{photo.relative_to(ROOT)} -> {[x-1 for x in ids]} (札: {ids})")
    if not args.build:
        print("\nDRY RUN: ファイルは変更していません。--build を付けると実行します。")
        return
    if output.exists():
        ap.error(f"出力先が既にあります（上書き禁止）: {output}")
    labels = output / "labels"
    previews = output / "previews"
    labels.mkdir(parents=True)
    previews.mkdir()
    report = []
    for photo, ids in plan:
        status, candidates_count = "FAIL", 0
        image = read_image(photo)
        selected, candidates = locate(image, len(ids), args.border_width, args.border_height)
        candidates_count = len(candidates)
        vis = image.copy()
        if selected is None:
            status = "FAIL: required number of separate cards not found"
            for _, corners, _ in candidates:
                cv2.polylines(vis, [corners.astype(np.int32)], True, (0, 0, 255), 2)
        else:
            lines = []
            for card_id, (_, corners, _) in zip(ids, selected):
                bbox = make_annotation(image, corners)
                if bbox is None:
                    raise ValueError(f"Invalid detected box: {photo.name}")
                lines.append(f"{card_id-1} " + " ".join(f"{x:.6f}" for x in bbox))
                cv2.polylines(vis, [corners.astype(np.int32)], True, (0, 165, 255), 3)
                cx, cy = corners.mean(axis=0)
                cv2.putText(vis, f"{card_id:03d}", (int(cx)-25, int(cy)),
                            cv2.FONT_HERSHEY_SIMPLEX, .85, (0, 0, 255), 2)
            (labels / (photo.stem + ".txt")).write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )
            status = "REVIEW"
        height, width = vis.shape[:2]
        scale = min(1.0, 1100 / max(height, width))
        if scale < 1:
            vis = cv2.resize(vis, (round(width * scale), round(height * scale)))
        save_image(previews / (photo.stem + ".jpg"), vis)
        report.append({
            "filename": photo.name,
            "card_ids_left_to_right": ";".join(f"{x:03d}" for x in ids),
            "expected_cards": len(ids),
            "candidates": candidates_count,
            "status": status,
        })
        print(f"{photo.name}: {status}")
    with (output / "report.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    print(f"\n{sum(r['status']=='REVIEW' for r in report)}/40 provisional labels.")
    print(f"Review previews: {previews}")
    print("REVIEWは自動生成結果です。画像40枚すべてを目視確認してください。")


if __name__ == "__main__":
    main()

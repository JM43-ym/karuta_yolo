"""Build a YOLO100 dataset using three existing Train stages and new independent Val.

Default DRY RUN. Existing Train images are not copied or rewritten.
Val images/labels are copied under color/type-prefixed filenames into a NEW
directory (300 pictures, 600 objects). Test photos are never included.
Green Val is REANNOTATED with global class IDs, not its legacy local IDs.

  uv run --no-sync python scripts/dataset/build_karuta100_dataset.py
  uv run --no-sync python scripts/dataset/build_karuta100_dataset.py --build --confirm-independent-val

The generated data.yaml contains a list of absolute Train IMAGE directories
and a relative Val directory, compatible with Ultralytics YOLO.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COLORS = ("green", "blue", "pink", "yellow", "orange")
STAGES = (
    "karuta100_top_rot90_270_pm10_h03_stage1",
    "karuta100_video_near_front_15_aug_stage2",
    "karuta100_synthetic_multi_h03_stage3",
)
OUT = ROOT / "data/datasets/karuta100_complete_h03_val300"
EXTS = (".png", ".jpg", ".jpeg")


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def get_images(folder):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTS)


def validate_box_file(path, expected):
    if not path.is_file():
        raise FileNotFoundError(path)
    lines = [l.split() for l in path.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    if len(lines) != len(expected):
        raise ValueError(f"{path}: label count {len(lines)} != {len(expected)}")
    for item, cid in zip(lines, expected):
        if len(item) != 5 or int(item[0]) != cid - 1:
            raise ValueError(f"{path}: wrong global class; expected card {cid}")
        box = tuple(float(x) for x in item[1:])
        cx, cy, w, h = box
        if not all(math.isfinite(x) for x in box) or w <= 0 or h <= 0 or (
            cx - w/2 < -0.00001 or cx + w/2 > 1.00001 or
            cy - h/2 < -0.00001 or cy + h/2 > 1.00001
        ):
            raise ValueError(f"{path}: invalid bbox {box}")


def validate_train():
    results = []
    target_counts = (12600, 21000, 800)
    for stage, count in zip(STAGES, target_counts):
        folder = ROOT / "data/datasets" / stage
        images = folder / "images/train"
        labels = folder / "labels/train"
        pictures = get_images(images)
        if len(pictures) != count:
            raise ValueError(f"{stage}: expected {count} images; found {len(pictures)}")
        txt = sorted(labels.glob("*.txt")) if labels.is_dir() else []
        if len(txt) != count:
            raise ValueError(f"{stage}: expected {count} labels; found {len(txt)}")
        if {p.stem for p in pictures} != {p.stem for p in txt}:
            raise ValueError(f"{stage}: image/label basenames do not match")
        # Check label range of all Train samples. Scales to 34,400 labels.
        occurrences = Counter()
        for p in txt:
            for line in p.read_text(encoding="utf-8-sig").splitlines():
                fields = line.split()
                if len(fields) != 5:
                    raise ValueError(f"Invalid Train label row: {p}")
                cls = int(fields[0])
                if cls < 0 or cls >= 100:
                    raise ValueError(f"Class out of range: {p} -> {cls}")
                coords = [float(v) for v in fields[1:]]
                cx, cy, w, h = coords
                if (not all(math.isfinite(v) for v in coords) or w <= 0 or h <= 0
                    or cx-w/2 < -0.00001 or cx+w/2 > 1.00001
                    or cy-h/2 < -0.00001 or cy+h/2 > 1.00001):
                    raise ValueError(f"Invalid Train box: {p}")
                occurrences[cls] += 1
        if set(occurrences) != set(range(100)):
            raise ValueError(f"{stage}: Not all 100 classes represented")
        results.append((stage, images.resolve(), count, sum(occurrences.values())))
        print(f"OK Train: {stage}: images={count}, instances={sum(occurrences.values())}")
    return results


def validate_val():
    result = []
    all_cards = set()
    by_group = {}
    for color in COLORS:
        name = color + "20"
        metadata = sorted(read_csv(ROOT / "data/metadata" / (name + "_cards.csv")),
                          key=lambda r:r["group_id"])
        color_ids = [int(r["card_id"]) for r in metadata]
        if len(color_ids) != 20 or len(set(color_ids)) != 20:
            raise ValueError(f"{name}: Invalid card mapping")
        if all_cards.intersection(color_ids):
            raise ValueError(f"{name}: Duplicate class across colors")
        all_cards.update(color_ids)
        base = ROOT / "data/raw" / name / "val"
        types = (
            ("single", base / "single/top/h03_s02",
             ROOT / "data/annotations" / name / (name+"_h03_s02_val_single_100class")),
            ("two", base / "multi/two_cards",
             ROOT / "data/annotations" / name / (name+"_h03_multi_val_100class")),
            ("three", base / "multi/three_cards",
             ROOT / "data/annotations" / name / (name+"_h03_multi_val_100class")),
        )
        for kind, raw, annotated in types:
            images = get_images(raw)
            if len(images) != 20:
                raise ValueError(f"{raw}: expected 20, found {len(images)}")
            reports = read_csv(annotated / "report.csv")
            by_name = {row["filename"]:row for row in reports}
            for index in range(1, 21):
                if kind == "single":
                    expected_stem = f"card_{color_ids[index - 1]:03d}_top_h03_s02"
                    ids = [color_ids[index-1]]
                else:
                    expected_stem = f"{kind}_{index}"
                    ids = None
                matches = [p for p in images if p.stem == expected_stem]
                if len(matches) != 1:
                    raise ValueError(f"{raw}: expected 1 image named {expected_stem}.*")
                image = matches[0]
                row = by_name.get(image.name)
                if row is None or row.get("status") not in ("REVIEW", "MANUAL_REVIEW"):
                    raise ValueError(f"Missing/suspect report for {image}")
                if kind != "single":
                    ids = [int(x) for x in row["card_ids_left_to_right"].split(";")]
                    if len(ids) != (2 if kind == "two" else 3) or len(set(ids)) != len(ids) or not set(ids).issubset(color_ids):
                        raise ValueError(f"Incorrect card IDs: {image}")
                elif int(row["card_id"]) != ids[0] or int(row["class_id"]) != ids[0]-1:
                    raise ValueError(f"Wrong global class in single report: {image}")
                label = annotated / "labels" / (image.stem + ".txt")
                validate_box_file(label, ids)
                dest_stem = f"{name}_{kind}_{expected_stem}"
                result.append((image, label, dest_stem, name, kind, len(ids)))
            by_group[(name, kind)] = 20
        print(f"OK Val: {name}: 20 single + 20 two + 20 three = 60 images")
    if all_cards != set(range(1, 101)) or len(result) != 300:
        raise ValueError("Val requires 100 distinct card IDs / 300 images")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--confirm-independent-val", action="store_true",
                    help="I checked that Val was independently photographed, not from Train")
    ap.add_argument("--output", type=Path, default=OUT)
    args = ap.parse_args()
    out = (args.output if args.output.is_absolute() else ROOT / args.output).resolve()
    if (ROOT / "data/datasets").resolve() not in out.parents:
        ap.error("Output must be a NEW folder within data/datasets")
    if out.exists():
        ap.error(f"Output exists; refusing overwrite: {out}")
    train = validate_train()
    val = validate_val()
    print(f"\nREADY TO BUILD: Train={sum(r[2] for r in train)} images, "
          f"Val={len(val)} images / {sum(r[5] for r in val)} card instances")
    print("No Test included. Original Train and Val files unchanged.")
    if not args.build:
        print("DRY RUN ONLY. Add --build --confirm-independent-val after reviewing.")
        return
    if not args.confirm_independent_val:
        ap.error("Must explicitly confirm that Val photos were captured independently")
    image_dir, label_dir = out / "images/val", out / "labels/val"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    manifest = []
    for image, label, stem, color, kind, num in val:
        final_image = image_dir / (stem + image.suffix.lower())
        final_label = label_dir / (stem + ".txt")
        if final_image.exists() or final_label.exists():
            raise ValueError(f"Output name collision: {stem}")
        shutil.copy2(image, final_image)
        shutil.copy2(label, final_label)
        manifest.append((str(image.relative_to(ROOT)), str(label.relative_to(ROOT)),
                         final_image.name, color, kind, num))
    data = [
        "# YOLO 100-class; Train sources are referenced, not copied.",
        f"path: '{out.as_posix()}'",
        "train:",
    ]
    data.extend(f"  - '{directory.as_posix()}'" for _, directory, _, _ in train)
    data += ["val: images/val", "nc: 100", "names:"]
    data.extend(f"  {i}: '{i+1:03d}'" for i in range(100))
    (out / "data.yaml").write_text("\n".join(data) + "\n", encoding="utf-8")
    with (out / "val_manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(("source_image","source_label","dataset_image","color","kind","instances"))
        writer.writerows(manifest)
    with (out / "build_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer=csv.writer(f)
        writer.writerow(("split","source","images","instances"))
        for name, _, count, instances in train:
            writer.writerow(("train", name, count, instances))
        writer.writerow(("val", "single/two/three per color", len(val), sum(r[5] for r in val)))
    print(f"\nDATASET READY: {out / 'data.yaml'}")
    print(f"Train {sum(t[2] for t in train)} / Val {len(val)}; Test withheld.")
    print("Check Val preview images against photographed cards before training.")


if __name__ == "__main__":
    main()

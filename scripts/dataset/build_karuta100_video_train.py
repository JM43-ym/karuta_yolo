"""Build Train-only augmented frames from all 100 cards' reviewed LR/FB videos.

Default performs full input checks without writing. Use --build to generate.
Green20's video labels, like the other colors, already use GLOBAL class IDs.
The 3 scales and 7 rotations reproduce green20's earlier video augmentation.

  uv run --no-sync python scripts/dataset/build_karuta100_video_train.py
  uv run --no-sync python scripts/dataset/build_karuta100_video_train.py --build

Output: data/datasets/karuta100_video_near_front_15_aug_stage2/
This is separate from the 12600 top augmentation images.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from collections import Counter
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from dataset.generate_rotations import ROOT, load_image, save_png, write_label
from dataset.build_green20_near_front_multi_val import augment_scaled, get_corners_from_normalized

COLORS = ("green", "blue", "pink", "yellow", "orange")
DIRECTIONS = ("LR", "FB")
SCALES = (1.0, 0.69710, 0.46421)
ROTATIONS = tuple(range(-15, 16, 5))
FRAME_SET = "near_front_15"
DEFAULT_OUTPUT = ROOT / "data/datasets/karuta100_video_near_front_15_aug_stage2"
IMAGE_RE = re.compile(r"^card_(\d{3})_(LR|FB)_h01_s01_f\d{6}\.png$", re.I)


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def validate_label(path, expected_cls):
    if not path.is_file():
        raise FileNotFoundError(path)
    data = [line.split() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(data) != 1 or len(data[0]) != 5 or int(data[0][0]) != expected_cls:
        raise ValueError(f"Wrong video label/class: {path}")
    box = [float(v) for v in data[0][1:]]
    if (not all(math.isfinite(v) for v in box)
            or not all(0 <= v <= 1 for v in box)
            or box[2] <= 0 or box[3] <= 0
            or box[0] - box[2] / 2 < -0.00001
            or box[0] + box[2] / 2 > 1.00001
            or box[1] - box[3] / 2 < -0.00001
            or box[1] + box[3] / 2 > 1.00001):
        raise ValueError(f"Invalid bbox: {path}")
    return box


def verify_sources():
    sources = []
    ids_all = set()
    for color in COLORS:
        name = color + "20"
        metadata = read_csv(ROOT / "data/metadata" / (name + "_cards.csv"))
        ids = {int(row["card_id"]) for row in metadata}
        if len(metadata) != 20 or len(ids) != 20 or not all(1 <= cid <= 100 for cid in ids):
            raise ValueError(f"{name}: Invalid metadata")
        if ids & ids_all:
            raise ValueError(f"{name}: Overlapping class IDs across color sets")
        ids_all.update(ids)
        for direction in DIRECTIONS:
            folder = ROOT / "data/raw" / name / "train/single/oblique/extracted/h01_s01" / direction / FRAME_SET
            ann = ROOT / "data/annotations/video_frames" / name / "h01_s01" / FRAME_SET / (direction + "_annotated")
            if not folder.is_dir():
                raise FileNotFoundError(folder)
            report_rows = read_csv(ann / "annotation_report.csv")
            by_name = {row["image"]: row for row in report_rows}
            images = sorted(folder.glob("*.png"))
            if len(images) != 100 or len(report_rows) != 100 or len(by_name) != 100 or set(by_name) != {p.name for p in images}:
                raise ValueError(f"{name}/{direction}: Need 100 PNGs and 100 matching report rows")
            counts = Counter()
            for p in images:
                match = IMAGE_RE.fullmatch(p.name)
                if not match or match.group(2).upper() != direction:
                    raise ValueError(f"Unexpected filename: {p}")
                cid = int(match.group(1))
                if cid not in ids:
                    raise ValueError(f"Card {cid} not in {name} metadata: {p}")
                counts[cid] += 1
                row = by_name[p.name]
                if row["status"] not in ("REVIEW", "MANUAL_REVIEW") or int(row["card_id"]) != cid or int(row["class_id"]) != cid - 1:
                    raise ValueError(f"Unapproved/wrong report row: {p.name}")
                label = ann / "labels" / (p.stem + ".txt")
                bbox = validate_label(label, cid - 1)
                sources.append((p, cid - 1, bbox, name))
            if any(counts[cid] != 5 for cid in ids):
                raise ValueError(f"{name}/{direction}: Expected 5 frames per card; found {dict(counts)}")
            print(f"OK {name}/{direction}: 100 frames, labels, report; 5 per card")
    if ids_all != set(range(1, 101)) or len(sources) != 1000:
        raise ValueError("Not all 100 classes / 1000 frames represented")
    return sources


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = ap.parse_args()
    out = (args.output if args.output.is_absolute() else ROOT / args.output).resolve()
    if (ROOT / "data/datasets").resolve() not in out.parents:
        ap.error("Output must be a new directory under data/datasets")
    if out.exists():
        ap.error(f"Output already exists, refusing overwrite: {out}")
    sources = verify_sources()
    expected = len(sources) * len(SCALES) * len(ROTATIONS)
    print(f"Scales: {SCALES}")
    print(f"Rotations: {ROTATIONS}")
    print(f"Video source frames: {len(sources)}; generated: {expected}")
    print(f"Output: {out}")
    if not args.build:
        print("CHECK ONLY: No changes. Add --build to generate.")
        return

    images = out / "images/train"
    labels = out / "labels/train"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    written = 0
    try:
        for index, (p, cls, box, color) in enumerate(sources, 1):
            img = load_image(p)
            points = get_corners_from_normalized(box, img.shape)
            for si, scale in enumerate(SCALES):
                for angle in ROTATIONS:
                    augmented, xywh = augment_scaled(img, points, scale, angle)
                    angle_tag = f"m{abs(angle):02d}" if angle < 0 else f"p{angle:02d}"
                    stem = f"{color}_{p.stem}_scale{si}_rot{angle_tag}"
                    save_png(images / (stem + ".png"), augmented)
                    write_label(labels / (stem + ".txt"), cls, xywh)
                    written += 1
            if index % 25 == 0:
                print(f"[{index:04d}/1000] completed ({written} images)")
        if written != 21000:
            raise ValueError(f"Unexpected count: {written}")
        with (out / "build_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["source_frames", "scales", "rotations", "generated"])
            w.writerow([len(sources), len(SCALES), len(ROTATIONS), written])
        (out / "experiment_info.txt").write_text(
            "Train-only video augmentation for 100 classes.\n"
            "Frame set: near_front_15 (1000 frames = 100 cards x LR/FB x 5).\n"
            "Scales: 1.00000, 0.69710, 0.46421 (green20 reference).\n"
            "Rotations: -15..+15 every 5 deg (7 orientations).\n"
            "Classes: global card ID minus 1. Input image filter applied at runtime.\n"
            "No Val, synthetic images, or top images included yet.\n", encoding="utf-8"
        )
    except Exception:
        print(f"Incomplete output left for inspection: {out}. Source files unchanged.")
        raise
    print(f"READY: {written} video-augmented Train images at {out}")


if __name__ == "__main__":
    main()

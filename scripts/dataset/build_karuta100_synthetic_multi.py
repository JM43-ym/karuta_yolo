"""Generate 400 two-card and 400 three-card Train images for 100 karuta classes.

Reuses green20 synthesis helpers: Otsu card cutout, gray textured background,
h03 measured card size and same-image size consistency; each card is rotated
0/90/180/270 degrees. Sources are independent Train h01_s01 top photographs
only, never validation or test images. Global class ID = card number - 1.

Balanced schedule: 2-card set uses each class 8 times, 3-card set 12 times.
Default is a dry-run and verifies ALL 100 crops, reports and labels.

  uv run --no-sync python scripts/dataset/build_karuta100_synthetic_multi.py
  uv run --no-sync python scripts/dataset/build_karuta100_synthetic_multi.py --build

Creates new data/datasets/karuta100_synthetic_multi_h03_stage3/
No raw/green20/top/video/Val files are modified or overwritten.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from dataset.build_karuta100_top_train import check_sources
from dataset.generate_rotations import ROOT, load_image
from dataset.build_green20_synthetic_multi_train import (
    cutout, compose, make_background, measure_h03_card_size, save_image,
)

DEFAULT_OUTPUT = ROOT / "data/datasets/karuta100_synthetic_multi_h03_stage3"
SEED = 20261130


def read_single_label(path: Path, expected_cls: int):
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = [line.split() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(rows) != 1 or len(rows[0]) != 5 or int(rows[0][0]) != expected_cls:
        raise ValueError(f"Unexpected source YOLO label/class: {path}")
    box = [float(x) for x in rows[0][1:]]
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in box):
        raise ValueError(f"Invalid bbox: {path}")
    if min(box[2:]) <= 0:
        raise ValueError(f"Invalid bbox dimensions: {path}")
    return box


def source_cutouts(sources):
    """Return class->(crop,mask), validating original Train labels and pixels."""
    result = {}
    dims = set()
    for path, global_cls, _corners, color in sources:
        ann = ROOT / "data/annotations" / (color + "20") / ((color + "20") + "_h01_s01")
        # The green20 top labels are LOCAL (0..19); the other 80 are GLOBAL.
        if color == "green":
            mapping = ROOT / "data/metadata/green20_cards.csv"
            with mapping.open(encoding="utf-8-sig", newline="") as f:
                ids = [int(r["card_id"]) for r in sorted(csv.DictReader(f), key=lambda r: r["group_id"])]
            expected_cls = ids.index(global_cls + 1)
        else:
            expected_cls = global_cls
        label = ann / "labels" / (path.stem + ".txt")
        bbox = read_single_label(label, expected_cls)
        img = load_image(path)
        dims.add(img.shape[:2])
        crop, mask = cutout(img, bbox, path.name)
        if not (mask.ndim == 2 and crop.shape[:2] == mask.shape and np.count_nonzero(mask) > 100):
            raise ValueError(f"Invalid cutout/mask: {path.name}")
        result[global_cls] = (crop, mask)
    if len(result) != 100:
        raise ValueError(f"Need 100 distinct card cutouts, got {len(result)}")
    if len(dims) != 1:
        raise ValueError(f"Train source camera frame sizes disagree: {dims}")
    return result, next(iter(dims))


def balanced_groups(card_count, image_count, rng):
    """Create balanced unique-class compositions, 100 class IDs, per type."""
    slots = image_count * card_count
    if slots % 100:
        raise ValueError(f"{image_count} x {card_count} must be divisible by 100 for balanced groups")
    # Shuffle all classes in each 100-item pass: no repetitions within a group,
    # because group size 2/3 may straddle a pass boundary. Check and reshuffle.
    classes = []
    for _ in range(slots // 100):
        attempt = 0
        while True:
            batch = list(range(100))
            rng.shuffle(batch)
            candidate = classes + batch
            if all(len(set(candidate[i:i+card_count])) == card_count
                   for i in range(0, len(candidate) - card_count + 1, card_count)):
                classes = candidate
                break
            attempt += 1
            if attempt > 500:
                raise ValueError("Cannot create duplicate-free balanced schedule")
    groups = [classes[i:i+card_count] for i in range(0, slots, card_count)]
    if len(groups) != image_count or any(len(set(g)) != card_count for g in groups):
        raise AssertionError("Invalid balanced groups")
    return groups


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", action="store_true", help="Write 800 images and labels after verification")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    out = (args.output if args.output.is_absolute() else ROOT / args.output).resolve()
    if (ROOT / "data/datasets").resolve() not in out.parents:
        ap.error("Output must be a new subfolder in data/datasets")
    if out.exists():
        ap.error(f"Output exists: {out}; refusing overwrite")

    sources = check_sources()
    cutouts, frame_shape = source_cutouts(sources)
    short_side, long_side, reference_shape = measure_h03_card_size()
    if frame_shape != reference_shape:
        raise ValueError(f"Train frame {frame_shape} differs from green20 h03 reference {reference_shape}")
    rng = random.Random(args.seed)
    groups2 = balanced_groups(2, 400, rng)
    groups3 = balanced_groups(3, 400, rng)
    counts2 = Counter(c for group in groups2 for c in group)
    counts3 = Counter(c for group in groups3 for c in group)
    if set(counts2) != set(range(100)) or set(counts3) != set(range(100)):
        raise AssertionError("Missing class in balanced class schedule")

    print(f"OK: 100 top-image source cards, valid labels and cutout masks")
    print(f"h03 size: short={short_side}px, long={long_side}px; canvas={frame_shape[1]}x{frame_shape[0]}")
    print(f"Balanced synthetic 2-card: 400 images, each of 100 classes appears {min(counts2.values())} times")
    print(f"Balanced synthetic 3-card: 400 images, each of 100 classes appears {min(counts3.values())} times")
    print(f"Output: {out}")
    if not args.build:
        print("CHECK ONLY: no images or labels written. Add --build to create.")
        return

    images = out / "images/train"
    labels = out / "labels/train"
    previews = out / "previews"
    for directory in (images, labels, previews):
        directory.mkdir(parents=True)
    manifest = []
    try:
        for kind, groups in ((2, groups2), (3, groups3)):
            for i, classes in enumerate(groups, 1):
                # Same compose()/background methods as green20's synthesis.
                background = make_background(frame_shape[0], frame_shape[1], rng)
                placements = compose([cutouts[cls] for cls in classes], frame_shape, rng,
                                     short_side, long_side)
                show_preview = i <= 12
                preview = background.copy() if show_preview else None
                lines = []
                for cls, (x, y, card, mask) in zip(classes, placements):
                    ch, cw = card.shape[:2]
                    if x < 0 or y < 0 or x + cw > frame_shape[1] or y + ch > frame_shape[0]:
                        raise ValueError("Synthetic card extends outside frame")
                    background[y:y+ch, x:x+cw][mask > 0] = card[mask > 0]
                    ys, xs = np.where(mask > 0)
                    if not len(xs):
                        raise ValueError(f"Empty mask for class {cls}")
                    x0, x1 = x + int(xs.min()), x + int(xs.max()) + 1
                    y0, y1 = y + int(ys.min()), y + int(ys.max()) + 1
                    h, w = frame_shape
                    box = ((x0 + x1) / (2*w), (y0 + y1) / (2*h),
                           (x1 - x0) / w, (y1 - y0) / h)
                    if not all(0 <= value <= 1 for value in box) or min(box[2:]) <= 0:
                        raise ValueError(f"Bad synthetic bbox: class {cls}")
                    lines.append(f"{cls} " + " ".join(f"{value:.6f}" for value in box))
                    if show_preview:
                        preview[y:y+ch, x:x+cw][mask > 0] = card[mask > 0]
                        cv2.rectangle(preview, (x0, y0), (x1, y1), (0, 165, 255), 2)
                        cv2.putText(preview, f"{cls+1:03d}", (x0, max(18, y0-8)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                stem = f"synth_{kind}cards_{i:04d}"
                save_image(images / (stem + ".png"), background)
                (labels / (stem + ".txt")).write_text("\n".join(lines) + "\n", encoding="utf-8")
                if show_preview:
                    save_image(previews / (stem + "_preview.png"), preview)
                manifest.append((stem, kind, ";".join(f"{cls+1:03d}" for cls in classes),
                                 ";".join(str(cls) for cls in classes)))
            print(f"Created {len(groups)} synthetic {kind}-card images")
        with (out / "source_manifest.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("image_stem", "card_count", "card_ids", "global_class_ids"))
            writer.writerows(manifest)
        with (out / "class_balance.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("class_id", "card_id", "two_card_appearances", "three_card_appearances", "total"))
            for cls in range(100):
                writer.writerow((cls, f"{cls+1:03d}", counts2[cls], counts3[cls], counts2[cls]+counts3[cls]))
        (out / "h03_target_size.txt").write_text(
            f"reference=green20_h03_s01\nshort_side_px={short_side}\n"
            f"long_side_px={long_side}\nframe_width={frame_shape[1]}\n"
            f"frame_height={frame_shape[0]}\n",
            encoding="utf-8",
        )
        (out / "experiment_info.txt").write_text(
            "100 classes, 400 two-card and 400 three-card synthetic Train images.\n"
            "Green20 synthesis reused: Otsu cutout, dark-gray background, h03 card size,\n"
            "four 90-degree orientations, horizontally placed same-sized cards.\n"
            "Each class appears 8 times in two-card and 12 in three-card images.\n"
            "No Val/Test involved. No input smoothing saved; use runtime filter.\n",
            encoding="utf-8",
        )
    except Exception:
        print(f"Failed, partial output kept for inspection: {out}. Raw data remains untouched.")
        raise
    print(f"READY: 800 synthetic Train images and labels at {out}")
    print(f"Preview images: {previews} (24 labeled previews). Review card edges and labels.")


if __name__ == "__main__":
    main()

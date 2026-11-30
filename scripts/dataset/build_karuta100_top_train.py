"""Create 100-class top-only Train images, matching the recent green20 trial.

Default is validation/dry-run. No raw photos or annotations are modified.
Requires reviewed h01_s01 top photos for all five colors.
Uses the measured green20 apparent-size scales (1, 0.69710, 0.46421).
42 rotations: 90 +/-10 degrees and 270 +/-10 degrees at 1-degree steps.

Commands:
 uv run --no-sync python scripts/dataset/build_karuta100_top_train.py
 uv run --no-sync python scripts/dataset/build_karuta100_top_train.py --build

Output: data/datasets/karuta100_top_rot90_270_pm10_h03_stage1/
        images/train/, labels/train/, train.txt, build_summary.csv
This is a Train-only stage; Val/data.yaml and video/synthetic will be added later.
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

from dataset.generate_rotations import ROOT, load_image, save_png, get_corners, write_label
from dataset.build_green20_near_front_multi_val import augment_scaled

COLORS = ("green", "blue", "pink", "yellow", "orange")
SCALES = (1.0, 0.69710, 0.46421)
ROTATIONS = tuple((center + delta) % 360 for center in (90, 270) for delta in range(-10, 11))
DEFAULT_OUT = ROOT / "data/datasets/karuta100_top_rot90_270_pm10_h03_stage1"
EXT = {".png", ".jpg", ".jpeg"}


def check_sources():
    sources = []
    seen = set()
    for color in COLORS:
        name = color + "20"
        mapping = ROOT / "data/metadata" / (name + "_cards.csv")
        raw = ROOT / "data/raw" / name / "train/single/top/h01_s01"
        ann = ROOT / "data/annotations" / name / (name + "_h01_s01")
        if not (mapping.is_file() and raw.is_dir() and (ann / "report.csv").is_file()):
            raise FileNotFoundError(f"Missing metadata/photos/report for {name}")
        with mapping.open(encoding="utf-8-sig", newline="") as f:
            rows = sorted(csv.DictReader(f), key=lambda r: r["group_id"])
        if len(rows) != 20:
            raise ValueError(f"{name}: Expected 20 metadata rows")
        ids = [int(r["card_id"]) for r in rows]
        if len(set(ids)) != 20 or not all(1 <= x <= 100 for x in ids):
            raise ValueError(f"{name}: Incorrect card IDs")
        if set(ids) & seen:
            raise ValueError(f"{name}: Duplicate card ID across colors")
        seen.update(ids)
        expected_local = {cid: i for i, cid in enumerate(ids)}
        with (ann / "report.csv").open(encoding="utf-8-sig", newline="") as f:
            reports = list(csv.DictReader(f))
        by_name = {r["filename"]: r for r in reports}
        photos = sorted(p for p in raw.iterdir() if p.is_file() and p.suffix.lower() in EXT)
        if len(photos) != 20 or len(by_name) != 20 or set(by_name) != {p.name for p in photos}:
            raise ValueError(f"{name}: Need exactly 20 photos with matching report entries")
        for p in photos:
            m = re.fullmatch(r"card_(\d{3})_top_h01_s01\.(png|jpg|jpeg)", p.name, re.I)
            if not m:
                raise ValueError(f"Bad filename: {p}")
            cid = int(m.group(1))
            if cid not in ids:
                raise ValueError(f"{p}: Card ID not in metadata")
            row = by_name[p.name]
            original_class = expected_local[cid] if color == "green" else cid - 1
            if int(row["card_id"]) != cid or int(row["class_id"]) != original_class or row["status"] not in ("REVIEW", "MANUAL_REVIEW"):
                raise ValueError(f"{p.name}: Report card/class/status mismatch")
            label = ann / "labels" / (p.stem + ".txt")
            if not label.is_file():
                raise FileNotFoundError(label)
            lines = [ln.split() for ln in label.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
            if len(lines) != 1 or len(lines[0]) != 5 or int(lines[0][0]) != original_class:
                raise ValueError(f"Unexpected source label class: {label}")
            img = load_image(p)
            points = get_corners(row, p, img.shape)
            sources.append((p, cid - 1, points, color))
        print(f"OK {name}: 20 photos + reports + labels")
    if seen != set(range(1, 101)) or len(sources) != 100:
        raise ValueError("Metadata does not cover all 100 distinct card IDs")
    return sources


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", action="store_true", help="Generate the 12600 Train-only images")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    out = (args.output if args.output.is_absolute() else ROOT / args.output).resolve()
    if not (ROOT / "data/datasets").resolve() in out.parents:
        ap.error("Output must be a new directory directly under data/datasets")
    if out.exists():
        ap.error(f"Output already exists; no overwriting: {out}")
    sources = check_sources()
    print("Scales:", SCALES)
    print("Rotations:", ROTATIONS)
    print("Global YOLO classes: card_id - 1 (0..99); green20 is remapped on output only")
    print(f"Expected images: {len(sources)} x {len(SCALES)} x {len(ROTATIONS)} = 12600")
    print("Output:", out)
    if not args.build:
        print("CHECK ONLY: nothing saved or changed. Add --build after review.")
        return

    images = out / "images/train"
    labels = out / "labels/train"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    produced = 0
    try:
        for i, (source, cls, points, color) in enumerate(sources, 1):
            img = load_image(source)
            for si, scale in enumerate(SCALES):
                for rot in ROTATIONS:
                    augmented, xywh = augment_scaled(img, points, scale, rot)
                    stem = f"{color}20_{source.stem}_scale{si}_rot{rot:03d}"
                    save_png(images / (stem + ".png"), augmented)
                    write_label(labels / (stem + ".txt"), cls, xywh)
                    produced += 1
            print(f"[{i:03d}/100] {color}20 {source.name} -> 126 images")
        if produced != 12600:
            raise ValueError(f"Unexpected output count: {produced}")
        (out / "train.txt").write_text(
            "\n".join(p.resolve().as_posix() for p in sorted(images.glob("*.png"))) + "\n",
            encoding="utf-8",
        )
        with (out / "build_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["type", "source_cards", "scale_count", "rotation_count", "generated_images"])
            w.writerow(["top", 100, len(SCALES), len(ROTATIONS), produced])
        (out / "experiment_info.txt").write_text(
            "Train-only top-view stage; 100 classes (class = card_id - 1).\n"
            "Scales: 1.00000, 0.69710, 0.46421 (green20 measurements).\n"
            "Rotations: 90 +/-10, 270 +/-10, step 1; 42 angles.\n"
            "No smoothing or grayscale is saved; apply at model runtime.\n"
            "No video images, synthetic cards, or Val included yet.\n",
            encoding="utf-8",
        )
    except Exception:
        print(f"Build incomplete, please inspect: {out}. No source files modified.")
        raise
    print(f"READY: {produced} Train-only images. Output: {out}")


if __name__ == "__main__":
    main()

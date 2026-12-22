"""Add brightness-only Train variants to Stage6 YOLO100 without modifying originals.

DRY RUN:
  uv run --no-sync python scripts/dataset/build_karuta100_lighting.py

SMOKE TEST (separate output; not for full training):
  uv run --no-sync python scripts/dataset/build_karuta100_lighting.py --build --limit-per-stage 5 --output data/datasets/karuta100_lighting_smoke

FULL BUILD (two variants per original, ~68,800 new images):
  uv run --no-sync python scripts/dataset/build_karuta100_lighting.py --build

Brightness factors are pixel multipliers, NOT calibrated lux values.
Original Train and Val are referenced in the generated YAML; Test is untouched.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "data/datasets/karuta100_complete_h03_val300/data.yaml"
DEFAULT_OUT = ROOT / "data/datasets/karuta100_stage7_brightness"
EXTS = {".png", ".jpg", ".jpeg"}
EXPECTED_STAGE_COUNTS = (12600, 21000, 800)


def read_rgb(p: Path) -> np.ndarray:
    bgr = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Could not read image: {p}")
    return bgr


def write_png(p: Path, bgr: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError(f"Could not encode {p}")
    encoded.tofile(str(p))


def get_sources(config: dict) -> tuple[list[Path], Path]:
    base = Path(config["path"]).resolve()
    train = config["train"]
    if isinstance(train, str):
        train = [train]
    if len(train) != 3:
        raise ValueError(f"Expected Stage6 3 train sources, got {len(train)}")
    dirs = [Path(p) if Path(p).is_absolute() else base / p for p in train]
    val = Path(config["val"])
    val = val if val.is_absolute() else base / val
    return [p.resolve() for p in dirs], val.resolve()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-yaml", type=Path, default=OLD)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--factors", type=float, nargs="+", default=[1.25, 1.45],
                    help="Pixel multipliers; no corresponding lux is claimed")
    ap.add_argument("--limit-per-stage", type=int, default=0,
                    help="Preview: at most N original images from each stage; 0 means all")
    ap.add_argument("--build", action="store_true",
                    help="Actually generate brightness variants; otherwise dry run")
    args = ap.parse_args()
    src = (args.source_yaml if args.source_yaml.is_absolute()
           else ROOT / args.source_yaml).resolve()
    out = (args.output if args.output.is_absolute()
           else ROOT / args.output).resolve()
    if not src.is_file():
        ap.error(f"Source YAML does not exist: {src}")
    if out.exists():
        ap.error(f"Output already exists (will not overwrite): {out}")
    if (ROOT / "data/datasets").resolve() not in out.parents:
        ap.error("--output must be a new directory inside data/datasets")
    if args.limit_per_stage < 0:
        ap.error("--limit-per-stage must be >= 0")
    factors = args.factors
    if not factors or len(set(factors)) != len(factors) or any(not 0.5 <= v <= 1.8 or v == 1.0 for v in factors):
        ap.error("Factors must be unique, between 0.5 and 1.8, excluding 1.0")
    config = yaml.safe_load(src.read_text(encoding="utf-8-sig"))
    sources, val = get_sources(config)
    if not val.is_dir():
        ap.error(f"Source Val missing: {val}")
    files_per_stage = []
    total = 0
    for idx, folder in enumerate(sources):
        labeldir = Path(str(folder).replace("/images/train", "/labels/train").replace("\\images\\train", "\\labels\\train"))
        if labeldir == folder or not labeldir.is_dir():
            ap.error(f"Corresponding labels/train not found for {folder}")
        originals = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTS)
        if not originals:
            ap.error(f"No train images: {folder}")
        if args.limit_per_stage == 0 and len(originals) != EXPECTED_STAGE_COUNTS[idx]:
            ap.error(f"Unexpected Stage{idx+1} source count: {len(originals)}")
        for p in originals:
            if not (labeldir / (p.stem + ".txt")).is_file():
                ap.error(f"Missing training label: {p}")
        selected = originals[:args.limit_per_stage] if args.limit_per_stage else originals
        files_per_stage.append((folder, labeldir, selected))
        total += len(selected)
        print(f"Stage{idx+1}: originals selected={len(selected)} / {len(originals)}")
    print(f"New PNG images: {total * len(factors)}, factors={factors}")
    print("Train originals remain unchanged and referenced; Val/Test are not augmented.")
    if not args.build:
        print("DRY RUN ONLY: add --build to generate. Use --limit-per-stage 5 for a small test.")
        return

    image_dir = out / "images/train"
    label_dir = out / "labels/train"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    stats = Counter()
    with (out / "augmentation_manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("stage", "original_image", "factor", "new_image", "new_label",
                         "mean_gray_original", "mean_gray_augmented",
                         "pct_pixels_clipped_255"))
        for stage_i, (folder, labels, originals) in enumerate(files_per_stage, 1):
            for original in originals:
                raw = read_rgb(original)
                gray_orig = float(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).mean())
                for factor in factors:
                    code = f"{round(factor * 100):03d}"
                    stem = f"s{stage_i}_{original.stem}_light{code}"
                    new_img = image_dir / (stem + ".png")
                    new_label = label_dir / (stem + ".txt")
                    if new_img.exists() or new_label.exists():
                        raise ValueError(f"Output name collision: {stem}")
                    scaled_float = raw.astype(np.float32) * factor
                    augmented = np.clip(scaled_float, 0, 255).astype(np.uint8)
                    write_png(new_img, augmented)
                    new_label.write_bytes((labels / (original.stem + ".txt")).read_bytes())
                    gray_aug = float(cv2.cvtColor(augmented, cv2.COLOR_BGR2GRAY).mean())
                    clipped = float((scaled_float >= 255).any(axis=2).mean() * 100)
                    writer.writerow((stage_i, str(original), factor, str(new_img), str(new_label),
                                     round(gray_orig, 2), round(gray_aug, 2), round(clipped, 2)))
                    stats[f"stage{stage_i}"] += 1
            print(f"Stage{stage_i}: generated {stats[f'stage{stage_i}']} augmented images")

    # Include the original three Train sources + one new Train source; preserve Val.
    new_yaml = dict(config)
    new_yaml["path"] = out.as_posix()
    new_yaml["train"] = [p.as_posix() for p in sources] + [image_dir.resolve().as_posix()]
    new_yaml["val"] = val.as_posix()
    # Preserve any original test directive, but do not add any test data to training.
    (out / "data.yaml").write_text(yaml.safe_dump(
        new_yaml, allow_unicode=True, sort_keys=False), encoding="utf-8")
    info = dict(source_yaml=str(src), factors=factors,
                generated_images=sum(stats.values()), per_stage=dict(stats),
                note="Uncalibrated digital intensity augmentation; no lux equivalence",
                train_original_images=34400, val_original_images=300,
                source_images_unchanged=True)
    (out / "augmentation_summary.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"READY: {out / 'data.yaml'}")
    print(f"Train images referenced: 34,400 original + {sum(stats.values())} augmented")
    print("Please inspect example PNG files and brightness clipping rates before training.")


if __name__ == "__main__":
    main()

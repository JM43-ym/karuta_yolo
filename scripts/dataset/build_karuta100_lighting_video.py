"""Build a SMALL illumination-augmented supplement for the actual YOLO100 Stage6.

SOURCE: independently reviewed near_front_15 TRAIN video frames, 608 lx setup.
Select equally from LR and FB directions; one middle frame among 5 per direction
by default => 100 cards x 2 directions = 200 selected originals.
Make 4 lighting variants each: brightness 1.20 / 1.40, left/right illumination
gradients (base 1.20; 20% modulation). 800 NEW images, not 68,800.
No source image, annotation, Stage6 Train, Val, or Test is overwritten.

DRY RUN (prints selected classes/counts, writes nothing):
  uv run --no-sync python scripts/dataset/build_karuta100_lighting_video.py
SMOKE:
  uv run --no-sync python scripts/dataset/build_karuta100_lighting_video.py --build --limit-cards 5 --output data/datasets/karuta100_stage7_lighting_video_smoke
FULL:
  uv run --no-sync python scripts/dataset/build_karuta100_lighting_video.py --build

Lighting multipliers are UNCALIBRATED pixel adjustments, NOT actual lux.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict, Counter
from pathlib import Path
import cv2
import numpy as np
import yaml

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
from dataset.build_karuta100_video_train import verify_sources

ROOT = Path(__file__).resolve().parents[2]
STAGE6 = ROOT / "data/datasets/karuta100_oriented90_270_complete_stage6/data.yaml"
DEFAULT_OUT = ROOT / "data/datasets/karuta100_stage7_lighting_video"


def image_read(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    arr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if arr is None:
        raise ValueError(f"Cannot decode {path}")
    return arr


def image_write(path: Path, img: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"Image encoding failed: {path}")
    encoded.tofile(str(path))


def select_frames(all_sources, limit_cards: int, per_direction: int):
    grouped = defaultdict(list)
    for path, cls, box, color in all_sources:
        direction = "LR" if "_LR_" in path.name else "FB" if "_FB_" in path.name else None
        if direction is None:
            raise ValueError(f"Unexpected source orientation name: {path}")
        grouped[(cls, direction)].append((path, cls, box, color, direction))
    all_classes = sorted({cls for cls, _ in grouped})
    if len(all_classes) != 100:
        raise ValueError("Expected 100 card classes in near_front_15")
    selected = []
    for cls in all_classes[:limit_cards or None]:
        for direction in ("LR", "FB"):
            options = sorted(grouped[(cls, direction)], key=lambda x: x[0].name)
            if len(options) != 5:
                raise ValueError(f"Card {cls+1:03d}, {direction}: expected exactly 5 frames")
            # Deterministic evenly spaced selection, centered at index 2 for 1.
            if per_direction == 1:
                indices = [2]
            elif per_direction == 2:
                indices = [1, 3]
            else:
                indices = [0, 2, 4]
            selected.extend(options[i] for i in indices)
    return selected


def convert(raw: np.ndarray, mode: str) -> tuple[np.ndarray, float]:
    h, w = raw.shape[:2]
    if mode == "bright120":
        field = 1.20
    elif mode == "bright140":
        field = 1.40
    elif mode == "right_dark20":
        x = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
        field = 1.20 * (1.0 - 0.20*x)
    elif mode == "right_bright20":
        x = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
        field = 1.20 * (1.0 + 0.20*x)
    else:
        raise ValueError(mode)
    scaled = raw.astype(np.float32) * field
    clipping = float(np.any(scaled >= 255, axis=2).mean()*100.0)
    return np.clip(scaled, 0, 255).astype(np.uint8), clipping


def abs_path(item, base):
    p = Path(item)
    return (p if p.is_absolute() else base/p).resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--limit-cards", type=int, default=0,
                        help="For smoke testing only: 1..100, 0 means all 100")
    parser.add_argument("--per-direction", type=int, choices=(1,2,3), default=1)
    parser.add_argument("--source-yaml", type=Path, default=STAGE6)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = abs_path(args.output, ROOT)
    src = abs_path(args.source_yaml, ROOT)
    if args.limit_cards < 0 or args.limit_cards > 100:
        parser.error("--limit-cards must be 0..100")
    if (ROOT / "data/datasets").resolve() not in out.parents:
        parser.error("--output must be inside data/datasets")
    if out.exists():
        parser.error(f"Refusing to overwrite an existing folder: {out}")
    if not src.is_file():
        parser.error(f"Stage6 YAML not found: {src}")
    config = yaml.safe_load(src.read_text(encoding="utf-8-sig"))
    base = abs_path(config["path"], src.parent)
    original_train = [abs_path(x, base) for x in config["train"]]
    if len(original_train) != 3 or any(not x.is_dir() for x in original_train):
        parser.error(f"Stage6 must contain exactly three valid train directories: {original_train}")
    val = abs_path(config["val"], base)
    if not val.is_dir():
        parser.error(f"Stage6 Val not found: {val}")
    sources = verify_sources()
    selected = select_frames(sources, args.limit_cards, args.per_direction)
    types = ("bright120", "bright140", "right_dark20", "right_bright20")
    expected = len(selected)*len(types)
    print(f"Selected {len(selected)} raw near-front frames from {len({cls for _,cls,*_ in selected})} classes")
    print(f"New images: {len(selected)} x {len(types)} = {expected}")
    print(f"Unmodified Stage6 Train sources: {len(original_train)}, Val: {val}")
    print("WARNING: levels are NOT calibrated 600-900 lx simulations.")
    if not args.build:
        print("DRY RUN ONLY. Add --build after confirming source counts.")
        return
    idir = out / "images/train"
    ldir = out / "labels/train"
    idir.mkdir(parents=True)
    ldir.mkdir(parents=True)
    report = []
    by_class = Counter()
    for i, (path, cls, bbox, color, direction) in enumerate(selected, 1):
        raw = image_read(path)
        mean_before = float(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).mean())
        for mode in types:
            transformed, clipped = convert(raw, mode)
            stem = f"{color}_{path.stem}_{mode}"
            output_image = idir / (stem + ".png")
            output_label = ldir / (stem + ".txt")
            if output_image.exists() or output_label.exists():
                raise RuntimeError(f"Collision: {stem}")
            image_write(output_image, transformed)
            # Global YOLO class index (card ID - 1), original reviewed bbox.
            output_label.write_text(
                f"{cls} " + " ".join(f"{v:.8f}" for v in bbox) + "\n", encoding="utf-8")
            mean_after = float(cv2.cvtColor(transformed, cv2.COLOR_BGR2GRAY).mean())
            report.append((cls+1, color, direction, path.name, mode, output_image.name,
                           round(mean_before, 2), round(mean_after, 2), round(clipped, 2)))
            by_class[cls+1] += 1
        if i % 25 == 0:
            print(f"Processed {i}/{len(selected)} frames")
    expected_per_class = 2 * args.per_direction * len(types)
    if any(v != expected_per_class for v in by_class.values()):
        raise RuntimeError(f"Uneven class balance: {by_class}")
    if len(report) != expected:
        raise RuntimeError("Incorrect output image count")
    with (out / "augmentation_manifest.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("card_id","color","direction","source_image","mode","output_image",
                         "source_mean_gray","augmented_mean_gray","pct_clipped_pixels"))
        writer.writerows(report)
    out_yaml = dict(config)
    out_yaml["path"] = out.as_posix()
    out_yaml["train"] = [p.as_posix() for p in original_train] + [idir.resolve().as_posix()]
    out_yaml["val"] = val.as_posix()
    if "test" in out_yaml:
        out_yaml["test"] = abs_path(out_yaml["test"], base).as_posix()
    (out / "data.yaml").write_text(yaml.safe_dump(out_yaml,allow_unicode=True,sort_keys=False),encoding="utf-8")
    (out / "augmentation_summary.json").write_text(json.dumps({
        "base_dataset": str(src), "selected_source_frames":len(selected),
        "generated_images":len(report), "variants":list(types),
        "note":"Pixel intensity transformation only; 608 lx capture, not physically calibrated.",
        "train_original_data_unchanged":True,"val_unchanged":True,"test_untouched":True,
        "class_counts":dict(by_class)
    },ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"READY: {out/'data.yaml'}")
    print(f"Created {len(report)} new images; Stage6 base images are referenced, not copied.")
    print("Review PNGs and clipping statistics before training.")


if __name__ == "__main__":
    main()

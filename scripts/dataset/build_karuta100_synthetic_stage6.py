"""Regenerate only the corrected 100-class synthetic set (Stage 6).

Reuse Stage 4 video, Stage 1 top and Stage 4 validation without modifications.
Generate 800 new images in a fresh folder; construct a new data.yaml.

Dry run:
  uv run --no-sync python scripts/dataset/build_karuta100_synthetic_stage6.py
Build:
  uv run --no-sync python scripts/dataset/build_karuta100_synthetic_stage6.py --build

Do not delete or overwrite any Stage 4 data.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0,str(SCRIPTS))

from dataset import build_karuta100_oriented_dataset as original
from dataset.build_karuta100_top_train import check_sources
from dataset.build_karuta100_synthetic_multi import source_cutouts
from dataset.build_green20_synthetic_multi_train import measure_h03_card_size

BASE=original.BASE
SYNTH6=BASE/"karuta100_synthetic_oriented90_270_stage6"
DATA6=BASE/"karuta100_oriented90_270_complete_stage6"
OLD=original.NEW


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build",action="store_true")
    args=ap.parse_args()
    original.safe_new(SYNTH6)
    original.safe_new(DATA6)
    for folder, count in ((original.TOP/"images/train",12600),
                          (original.VIDEO/"images/train",21000),
                          (OLD/"images/val",300)):
        found=len(original.images_in(folder))
        if found != count:
            raise ValueError(f"Expected {count} files in {folder}, found {found}")
    for p in original.images_in(OLD/"images/val"):
        original.read_labels(OLD/"labels/val"/(p.stem+".txt"))
    # Stage6 uses only 2-card, horizontal-four and vertical-five scenes.
    original.SYNTH_TYPES=((2,"two",300),(4,"horizontal_four",300),(5,"vertical_five",200))
    # Preview confirmed that the physical text direction is opposite to the old mapping.
    original.HORIZONTAL4_ANGLES=(270,270,90,90)
    groups=original.check_counts(None)
    cutouts,frame=source_cutouts(check_sources())
    short,long,ref=measure_h03_card_size()
    if frame != ref:
        raise ValueError("Source frame size differs from h03 reference")
    print("100 classes OK. Layouts: 2-card=300, horizontal4=300, vertical5=200.")
    print("Synthetic=800 images, each class=28 instances.")
    print("Horizontal four orientation fixed by slot: 270,270,90,90 (right,right,left,left).")
    print("Each class: 6x90 + 6x270 in horizontal-four images.")
    print(f"Stage6 synthetic: {SYNTH6}")
    print(f"Stage6 data.yaml: {DATA6/'data.yaml'}")
    if not args.build:
        print("DRY RUN ONLY. Stage4 assets are unchanged. Add --build to create.")
        return
    original.SYNTH=SYNTH6
    original.build_synthetic(cutouts,frame,short,long,groups)
    DATA6.mkdir(parents=True,exist_ok=False)
    train=[original.TOP/"images/train", original.VIDEO/"images/train",SYNTH6/"images/train"]
    val=OLD/"images/val"
    lines=[
        "# Stage6 100 classes: reuse Stage1 top, Stage4 video/Val; new Stage6 synthetic.",
        f"path: '{DATA6.as_posix()}'",
        "train:",
    ]
    lines.extend(f"  - '{p.resolve().as_posix()}'" for p in train)
    lines.extend([
        f"val: '{val.resolve().as_posix()}'",
        "nc: 100","names:",
    ])
    lines.extend(f"  {i}: '{i+1:03d}'" for i in range(100))
    (DATA6/"data.yaml").write_text("\n".join(lines)+"\n",encoding="utf-8")
    (DATA6/"experiment_info.txt").write_text(
        "Stage6 only changes the 800 synthetic Train images.\n"
        "100 classes: two=300, horizontal-four=300, vertical-five=200.\n"\n        "Horizontal 4-card = right,right,left,left (270,270,90,90).\n"
        "Balanced 90 and 270 orientations per card and kind.\n"
        "All existing 12,600 Top, 21,000 oblique Video and 300 Val reused.\n",
        encoding="utf-8",
    )
    print("READY: Train=34,400 images, Val=300 images, nc=100")
    print(f"Review: {SYNTH6/'previews'}")
    print(f"Training YAML: {DATA6/'data.yaml'}")


if __name__=="__main__":
    main()

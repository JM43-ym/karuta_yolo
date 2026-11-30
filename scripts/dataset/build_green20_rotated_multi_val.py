"""Create a separate Val60 dataset with ONLY 2/3-card photos rotated 90 or 270 degrees.

The 20 top-view single-card Val images are copied unchanged.
The 40 multi-card Val images get 90/270 orientations (20 per orientation).
All bounding boxes are rotated together with images. Previous Val is never edited.

Usage:
  uv run --no-sync python scripts/dataset/build_green20_rotated_multi_val.py
  uv run --no-sync python scripts/dataset/build_green20_rotated_multi_val.py --build
"""
from __future__ import annotations
import argparse
import csv
import shutil
from pathlib import Path
import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/"data/datasets/green20_near_front_multi_val"
CURRENT = ROOT/"data/datasets/green20_rot90_270_pm10_step1_multi_h03/data.yaml"
OUTPUT = ROOT/"data/datasets/green20_val_multi_rot90_270"


def decode(path):
    raw = np.fromfile(str(path), dtype=np.uint8)
    im = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f"Cannot decode {path}")
    return im


def write_png(path, im):
    ok, data = cv2.imencode(".png", im)
    if not ok:
        raise ValueError(f"PNG encode error: {path}")
    data.tofile(str(path))


def rotate_label(src_label, dst_label, angle):
    rows = []
    for raw in src_label.read_text(encoding="utf-8-sig").splitlines():
        if not raw.strip():
            continue
        parts = raw.split()
        if len(parts) != 5:
            raise ValueError(f"Invalid label: {src_label}: {raw}")
        cls = int(parts[0])
        cx,cy,w,h = [float(v) for v in parts[1:]]
        if angle == 90:        # clockwise
            cx,cy,w,h = 1-cy,cx,h,w
        elif angle == 270:    # counterclockwise
            cx,cy,w,h = cy,1-cx,h,w
        else:
            raise ValueError(angle)
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and
                0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f"Invalid rotated bbox: {src_label}")
        rows.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    if len(rows) not in (2,3):
        raise ValueError(f"Expected 2 or 3 cards in {src_label}, got {len(rows)}")
    dst_label.write_text("\n".join(rows)+"\n",encoding="utf-8")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base",type=Path,default=BASE)
    ap.add_argument("--current-data",type=Path,default=CURRENT)
    ap.add_argument("--output",type=Path,default=OUTPUT)
    ap.add_argument("--build",action="store_true")
    args=ap.parse_args()
    base=args.base.resolve()
    source_data=args.current_data.resolve()
    out=args.output.resolve()
    with source_data.open(encoding="utf-8-sig") as f:
        config=yaml.safe_load(f)
    val_img=base/"images/val"
    val_label=base/"labels/val"
    singles=sorted(val_img.glob("top_*.png"))
    twos=sorted(val_img.glob("two_*.png"))
    threes=sorted(val_img.glob("three_*.png"))
    if (len(singles),len(twos),len(threes)) != (20,20,20):
        ap.error(f"Expected 20/20/20 Val images; actual: {len(singles)}/{len(twos)}/{len(threes)}")
    for src in singles+twos+threes:
        if not (val_label/(src.stem+".txt")).is_file():
            ap.error(f"Missing label {src.name}")
    print(f"Single unchanged: {len(singles)}, 2-card rotated: {len(twos)}, 3-card rotated: {len(threes)}")
    print("Even-index multi: 90° clockwise; odd-index multi: 270° counterclockwise.")
    print(f"New Val: {out} (60 images). Original Val untouched.")
    if not args.build:
        print("CHECK ONLY: use --build to generate.")
        return
    if out.exists():
        ap.error(f"Output already exists; refusing overwrite: {out}")
    if ROOT not in out.parents or (ROOT/"data/raw") in out.parents:
        ap.error("Unsafe output directory")
    dest_im=out/"images/val"
    dest_la=out/"labels/val"
    dest_im.mkdir(parents=True)
    dest_la.mkdir(parents=True)
    manifest=[]
    try:
        for src in singles:
            shutil.copy2(src,dest_im/src.name)
            shutil.copy2(val_label/(src.stem+".txt"),dest_la/(src.stem+".txt"))
            manifest.append([src.name,"single",0,src.name])
        # Alternate angles within each of the two/three-card categories.
        for kind,files in (("two",twos),("three",threes)):
            for ix,src in enumerate(files):
                angle=90 if ix%2==0 else 270
                new=src.stem+f"_rot{angle:03d}.png"
                rot=cv2.rotate(decode(src),
                    cv2.ROTATE_90_CLOCKWISE if angle==90 else cv2.ROTATE_90_COUNTERCLOCKWISE)
                write_png(dest_im/new,rot)
                rotate_label(val_label/(src.stem+".txt"),dest_la/(Path(new).stem+".txt"),angle)
                manifest.append([src.name,kind,angle,new])
        # Preserve the EXACT previously generated Train split; only Val changes.
        newconfig=dict(config)
        newconfig["val"]=dest_im.as_posix()
        (out/"data.yaml").write_text(
            yaml.safe_dump(newconfig,allow_unicode=True,sort_keys=False),encoding="utf-8")
        with (out/"val_rotation_manifest.csv").open("w",encoding="utf-8-sig",newline="") as f:
            wr=csv.writer(f)
            wr.writerow(["original","type","rotation_cw_degrees","new_filename"])
            wr.writerows(manifest)
    except BaseException:
        print(f"Interrupted build; inspect incomplete output: {out}")
        raise
    print(f"READY: 60 Val images; data.yaml={out/'data.yaml'}")
    print("Use for NEW validation comparison only; do not overwrite old Val.")


if __name__=="__main__":
    main()

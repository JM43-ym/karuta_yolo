"""Build a NEW 100-class orientation-aligned karuta dataset.

Stages: video (21,000), synthetic (800), val (300), assembly (data.yaml).
Top source is reused unchanged (12,600 images).
No original/raw/old generated datasets are overwritten.

Dry run (source + class-balance checks only):
    uv run --no-sync python scripts/dataset/build_karuta100_oriented_dataset.py
Build on the research PC:
    uv run --no-sync python scripts/dataset/build_karuta100_oriented_dataset.py --build

Orientation: 90/270 degrees. Oblique video retains +/-15-degree jitter.
Validation images are whole-frame rotated: dimensions swap, no crops.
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

from dataset.generate_rotations import ROOT, load_image, save_png, write_label
from dataset.build_karuta100_video_train import verify_sources, SCALES
from dataset.build_karuta100_synthetic_multi import source_cutouts, balanced_groups
from dataset.build_karuta100_top_train import check_sources
from dataset.build_green20_near_front_multi_val import (
    augment_scaled, get_corners_from_normalized,
)
from dataset.build_green20_synthetic_multi_train import (
    make_background, measure_h03_card_size, save_image,
)

BASE = ROOT / "data/datasets"
TOP = BASE / "karuta100_top_rot90_270_pm10_h03_stage1"
OLD_VAL = BASE / "karuta100_complete_h03_val300"
VIDEO = BASE / "karuta100_video_oriented90_270_stage4"
SYNTH = BASE / "karuta100_synthetic_oriented90_270_stage4"
NEW = BASE / "karuta100_oriented90_270_complete_stage4"
SEED = 20261214
SYNTH_TYPES = ((2, "two", 200), (3, "three", 200),
               (4, "horizontal_four", 200), (5, "vertical_five", 200))
EXT = {".png", ".jpg", ".jpeg"}


def safe_new(folder: Path):
    folder = folder.resolve()
    if BASE.resolve() not in folder.parents or folder.exists():
        raise ValueError(f"Refusing to overwrite or write outside datasets: {folder}")


def images_in(folder: Path):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in EXT)


def verify_old_dataset():
    data = OLD_VAL / "data.yaml"
    if not data.is_file():
        raise FileNotFoundError(f"Old 100-class source dataset missing: {data}")
    source = images_in(OLD_VAL / "images/val")
    if len(source) != 300:
        raise ValueError(f"Expected 300 independent Val photographs, got {len(source)}")
    by_type = Counter()
    for p in source:
        parts = p.stem.split("_")
        if len(parts) < 3 or parts[1] not in ("single", "two", "three"):
            raise ValueError(f"Unrecognized Val naming: {p.name}")
        by_type[parts[1]] += 1
        rows = read_labels(OLD_VAL / "labels/val" / (p.stem + ".txt"))
        if len(rows) != {"single": 1, "two": 2, "three": 3}[parts[1]]:
            raise ValueError(f"Val boxes mismatch for {p.name}")
    if any(by_type[k] != 100 for k in ("single", "two", "three")):
        raise ValueError(f"Val categories unbalanced: {by_type}")
    return source


def read_labels(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)
    result = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"Bad YOLO row: {path}: {line}")
        cls = int(fields[0])
        coords = tuple(float(v) for v in fields[1:])
        if cls not in range(100) or not all(math.isfinite(v) for v in coords):
            raise ValueError(f"Bad class/coords: {path}")
        cx, cy, w, h = coords
        if w <= 0 or h <= 0 or cx-w/2 < -1e-5 or cx+w/2 > 1+1e-5 or cy-h/2 < -1e-5 or cy+h/2 > 1+1e-5:
            raise ValueError(f"Bounding box outside frame: {path}")
        result.append((cls, coords))
    return result


def horizontal_four_balanced_groups(rng, image_count=200):
    """Balanced four-card groups; each class has equal first/last-side slots.

    Each 25-image round uses each class once. Even rounds give equal
    opportunities to the 90-degree and 270-degree half of the row.
    """
    if image_count <= 0 or image_count % 50:
        raise ValueError("Horizontal-four image count must be a positive multiple of 50")
    rounds = image_count // 25
    rows = []
    for round_index in range(rounds):
        side_a = [c for c in range(100) if (c + round_index) % 2 == 0]
        side_b = [c for c in range(100) if (c + round_index) % 2 == 1]
        rng.shuffle(side_a)
        rng.shuffle(side_b)
        for k in range(25):
            rows.append(side_a[2*k:2*k+2] + side_b[2*k:2*k+2])
    per_class = image_count * 4 // 100
    occurrences = Counter(c for row in rows for c in row)
    left = Counter(c for row in rows for c in row[:2])
    right = Counter(c for row in rows for c in row[2:])
    if len(rows) != image_count or any(len(set(row)) != 4 for row in rows):
        raise AssertionError("Invalid four-card group schedule")
    if (set(occurrences.values()) != {per_class} or
            set(left.values()) != {per_class // 2} or
            set(right.values()) != {per_class // 2}):
        raise AssertionError("Horizontal-four class balance failed")
    return rows


HORIZONTAL4_ANGLES = (90, 90, 270, 270)  # Overridden in Stage6 to actual right-right-left-left.


def check_counts(paths):
    per_type = {}
    rng = random.Random(SEED)
    for n, name, amount in SYNTH_TYPES:
        groups = horizontal_four_balanced_groups(rng, amount) if name == 'horizontal_four' else balanced_groups(n, amount, rng)
        counts = Counter(c for group in groups for c in group)
        expected = n * amount / 100
        if expected != int(expected) or int(expected) % 2 or len(counts) != 100 or set(counts.values()) != {int(expected)}:
            raise AssertionError(f"Unbalanced {name}: {counts}")
        per_type[name] = (groups, counts)
    if any(sum(per_type[name][1][cls] for _, name, _ in SYNTH_TYPES) != 28 for cls in range(100)):
        raise AssertionError("All classes must occur exactly 28 times")
    return per_type


def build_video(sources):
    safe_new(VIDEO)
    idir, ldir = VIDEO / "images/train", VIDEO / "labels/train"
    idir.mkdir(parents=True)
    ldir.mkdir(parents=True)
    # Exactly 10 images per class (5 LR + 5 FB). First five -> 90, last five -> 270.
    by_cls = {}
    for p, cls, bbox, color in sources:
        by_cls.setdefault(cls, []).append((p, bbox, color))
    count = 0
    detail = []
    for cls in range(100):
        samples = sorted(by_cls[cls], key=lambda x: x[0].name)
        if len(samples) != 10:
            raise ValueError(f"Expected 10 oblique sources per class: {cls}")
        orientations = [90] * 5 + [270] * 5
        # Interleave both orientations across LR and FB whenever possible.
        rng = random.Random(SEED + cls)
        rng.shuffle(orientations)
        for (p, bbox, color), target in zip(samples, orientations):
            # User-confirmed source orientations: LR 0 degrees; FB 270 degrees.
            original = 0 if "_LR_" in p.name else 270 if "_FB_" in p.name else None
            if original is None:
                raise ValueError(f"Cannot identify LR/FB for {p}")
            img = load_image(p)
            corners = get_corners_from_normalized(bbox, img.shape)
            for si, scale in enumerate(SCALES):
                for delta in range(-15, 16, 5):
                    angle = (target - original + delta) % 360
                    aug, xywh = augment_scaled(img, corners, scale, angle)
                    stem = f"{color}_{p.stem}_scale{si}_target{target}_delta{delta:+03d}".replace("+", "p").replace("-", "m")
                    save_png(idir / (stem + ".png"), aug)
                    write_label(ldir / (stem + ".txt"), cls, xywh)
                    count += 1
            detail.append((cls, p.name, original, target))
    if count != 21000:
        raise AssertionError(f"Expected 21000 video images, got {count}")
    with (VIDEO / "orientation_manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        wr.writerow(("class_id", "source_file", "original_orientation", "target_orientation"))
        wr.writerows(detail)
    print(f"Video READY: {count} images, each class 5 sources at 90 and 5 at 270")


def card_oriented(crop, mask, target, short, long):
    # Normalize top source upright before resizing to h03 physical proportions.
    if crop.shape[1] > crop.shape[0]:
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
        mask = cv2.rotate(mask, cv2.ROTATE_90_CLOCKWISE)
    card = cv2.resize(crop, (short, long), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(mask, (short, long), interpolation=cv2.INTER_NEAREST)
    # np.rot90(...,1)=90 CCW, (...,3)=270 CCW.
    k = 1 if target == 90 else 3
    return np.rot90(card, k).copy(), np.rot90(alpha, k).copy()


def placements(cutouts, classes, orientation, layout, frame, short, long, rng):
    h, w = frame
    cards = [card_oriented(*cutouts[cls], angle, short, long)
             for cls, angle in zip(classes, orientation)]
    horizontal = layout != "vertical_five"
    gap = rng.choice((0, 3, 6, 12))
    if horizontal:
        group_w = sum(c.shape[1] for c, m in cards) + gap*(len(cards)-1)
        group_h = max(c.shape[0] for c, m in cards)
    else:
        group_w = max(c.shape[1] for c, m in cards)
        group_h = sum(c.shape[0] for c, m in cards) + gap*(len(cards)-1)
    margin = max(12, round(min(h, w)*0.05))
    if group_w + 2*margin > w or group_h + 2*margin > h:
        raise ValueError(f"Group too large for canvas: {layout} {group_w}x{group_h}")
    x = rng.randrange(margin, w-margin-group_w+1)
    y = rng.randrange(margin, h-margin-group_h+1)
    result = []
    for card, mask in cards:
        ch, cw = card.shape[:2]
        result.append((x, y, card, mask))
        if horizontal:
            x += cw + gap
        else:
            y += ch + gap
    return result


def build_synthetic(cutouts, frame, short, long, groups):
    safe_new(SYNTH)
    idir, ldir, pdir = SYNTH / "images/train", SYNTH / "labels/train", SYNTH / "previews"
    for path in (idir, ldir, pdir):
        path.mkdir(parents=True)
    rng = random.Random(SEED)
    rows, balance = [], Counter()
    orientation_balance = Counter()
    for n, name, amount in SYNTH_TYPES:
        sets, counts = groups[name]
        seen_in_kind = Counter()
        for index, classes in enumerate(sets, 1):
            # The horizontal4 layout is always [right, right, left, left].
            # Angle mapping is configurable in HORIZONTAL4_ANGLES;
            # visually check the previews to confirm actual text direction.
            ori = []
            for slot, cls in enumerate(classes):
                if name == "horizontal_four":
                    angle = HORIZONTAL4_ANGLES[slot]
                else:
                    angle = 90 if seen_in_kind[cls] % 2 == 0 else 270
                ori.append(angle)
                seen_in_kind[cls] += 1
                orientation_balance[(name, cls, angle)] += 1
            background = make_background(frame[0], frame[1], rng)
            coords = placements(cutouts, classes, ori, name, frame, short, long, rng)
            preview = background.copy() if index <= 12 else None
            label_rows = []
            for cls, (x,y,card,mask) in zip(classes, coords):
                ch, cw = card.shape[:2]
                ys, xs = np.where(mask > 0)
                if not len(xs):
                    raise ValueError(f"Empty foreground mask for class {cls}")
                x0, x1 = x+int(xs.min()), x+int(xs.max())+1
                y0, y1 = y+int(ys.min()), y+int(ys.max())+1
                if x0 < 0 or y0 < 0 or x1 > frame[1] or y1 > frame[0]:
                    raise ValueError(f"Card outside frame: {name} {index}")
                background[y:y+ch,x:x+cw][mask > 0] = card[mask > 0]
                cx = (x0+x1)/(2*frame[1])
                cy = (y0+y1)/(2*frame[0])
                bw = (x1-x0)/frame[1]
                bh = (y1-y0)/frame[0]
                label_rows.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                balance[cls] += 1
                if preview is not None:
                    # Paste card pixels as well as annotation overlays.
                    preview[y:y+ch, x:x+cw][mask > 0] = card[mask > 0]
                    cv2.rectangle(preview,(x0,y0),(x1,y1),(0,165,255),2)
                    cv2.putText(preview,f"{cls+1:03d}",(x0,max(16,y0-5)),
                                cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),2)
            stem = f"synth_{name}_{index:04d}"
            save_image(idir / (stem + ".png"), background)
            (ldir / (stem + ".txt")).write_text("\n".join(label_rows)+"\n",encoding="utf-8")
            if preview is not None:
                save_image(pdir / (stem + "_preview.png"), preview)
            rows.append((stem, name, n,
                         ";".join(f"{c+1:03d}" for c in classes),
                         ";".join(str(c) for c in classes),
                         ";".join(str(x) for x in ori)))
        for cls in range(100):
            if seen_in_kind[cls] != counts[cls]:
                raise AssertionError(f"Unbalanced {name} for class {cls}")
            if orientation_balance[(name,cls,90)] != counts[cls]//2 or orientation_balance[(name,cls,270)] != counts[cls]//2:
                raise AssertionError(f"Orientation imbalance for {name}, class {cls}")
    if len(rows) != 800 or set(balance.values()) != {28} or len(balance) != 100:
        raise AssertionError("Synthetic set must have 800 images and 28 instances per class")
    with (SYNTH / "source_manifest.csv").open("w",newline="",encoding="utf-8-sig") as f:
        wr=csv.writer(f);wr.writerow(("image_stem","layout","card_count","card_ids","class_ids","angles"));wr.writerows(rows)
    with (SYNTH / "class_balance.csv").open("w",newline="",encoding="utf-8-sig") as f:
        wr=csv.writer(f)
        kinds=[name for _, name, _ in SYNTH_TYPES]
        wr.writerow(("class_id","card_id",*kinds,"total"))
        for cls in range(100):
            wr.writerow((cls,f"{cls+1:03d}",*[groups[k][1][cls] for k in kinds],balance[cls]))
    (SYNTH / "experiment_info.txt").write_text(
        "100 classes; stage-specific layout counts:\\n" +
        "".join(f"{name}: {amount} images of {n} cards\\n" for n,name,amount in SYNTH_TYPES) +
        f"Each class appears {sum(n*amount for n,_,amount in SYNTH_TYPES)//100} times.\\n" +
        f"Horizontal-four left-to-right angles: {HORIZONTAL4_ANGLES}.\\n" +
        "Orientations strictly 90 or 270 degrees, balanced per class and layout.\\n"
        "h03 measured size; original Train top cutouts only; no Val/Test cutouts.\\n",
        encoding="utf-8")
    print("Synthetic READY: 800 images, 2800 instances; exactly 28 per class")


def rotate_val_image(image, labels, angle):
    h,w = image.shape[:2]
    if angle == 90:
        result = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        # source (x,y) -> (y,h?); 90 CCW in image coordinates: (y,horizontal?)
        # normalized original (cx,cy,w,h) => (cy,1-cx,h,w).
        transform = lambda b: (b[1], 1-b[0], b[3], b[2])
    else:
        result = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        transform = lambda b: (1-b[1], b[0], b[3], b[2])
    updated = [(cls, transform(box)) for cls, box in labels]
    for cls, (cx, cy, bw, bh) in updated:
        if min(cx,cy,bw,bh) < 0 or cx+bw/2 > 1+1e-5 or cy+bh/2 > 1+1e-5:
            raise ValueError("Invalid rotated validation box")
    return result, updated


def align_random_single_val(image, label, tolerance=10.0):
    """Align card's long axis to 90/270 +/-10, preserving image size.

    A rectangle's geometry cannot reveal whether its text is 90 or 270.
    Result MUST be visually reviewed before training.
    """
    cls, (cx, cy, bw, bh) = label
    h, w = image.shape[:2]
    x0, x1 = max(0, int((cx-bw/2)*w)), min(w, math.ceil((cx+bw/2)*w))
    y0, y1 = max(0, int((cy-bh/2)*h)), min(h, math.ceil((cy+bh/2)*h))
    roi = image[y0:y1, x0:x1]
    if min(roi.shape[:2]) < 20:
        raise ValueError("Single Val ROI too small")
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No white card foreground detected")
    contour = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(contour)
    rw, rh = rect[1]
    if min(rw, rh) < 12 or max(rw, rh) / min(rw, rh) < 1.10:
        raise ValueError("Suspicious card rectangle")
    corners = cv2.boxPoints(rect).astype(np.float32)
    corners += np.array([x0,y0], dtype=np.float32)
    edges = np.roll(corners,-1,axis=0)-corners
    vector = edges[np.argmax(np.linalg.norm(edges,axis=1))]
    theta = math.degrees(math.atan2(float(vector[1]),float(vector[0])))
    theta = ((theta+90)%180)-90
    correction = 0.0 if abs(theta) <= tolerance else theta
    center = np.mean(corners,axis=0)
    matrix = cv2.getRotationMatrix2D((float(center[0]),float(center[1])),correction,1.0)
    if abs(correction)<1e-5:
        rotated=image.copy()
        new_corners=corners
    else:
        median=np.median(image.reshape(-1,3),axis=0)
        rotated=cv2.warpAffine(image,matrix,(w,h),flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,borderValue=tuple(int(v) for v in median))
        new_corners=cv2.transform(corners.reshape(1,4,2),matrix)[0]
    lo,hi=np.min(new_corners,axis=0),np.max(new_corners,axis=0)
    if np.any(lo<0) or hi[0]>w or hi[1]>h:
        raise ValueError("Aligned card outside validation canvas")
    box=(float((lo[0]+hi[0])/(2*w)),float((lo[1]+hi[1])/(2*h)),
         float((hi[0]-lo[0])/w),float((hi[1]-lo[1])/h))
    return rotated,[(cls,box)],float(theta),float(correction)


def build_validation(sources):
    safe_new(NEW)
    idir, ldir = NEW / "images/val", NEW / "labels/val"
    idir.mkdir(parents=True)
    ldir.mkdir(parents=True)
    manifest=[]
    counters=Counter()
    for p in sources:
        kind = p.stem.split("_")[1]
        idx=counters[kind]
        counters[kind]+=1
        angle = 90 if idx%2 == 0 else 270
        image=load_image(p)
        source_labels=read_labels(OLD_VAL / "labels/val" / (p.stem+".txt"))
        if kind == "single":
            rotated,new_labels,theta,correction=align_random_single_val(image,source_labels[0])
            operation="auto_card_axis_align"
            amount=correction
        else:
            rotated,new_labels=rotate_val_image(image,source_labels,angle)
            operation="whole_image_quarter_turn"
            amount=angle
        save_png(idir / (p.stem + ".png"),rotated)
        with (ldir / (p.stem+".txt")).open("w",encoding="utf-8") as f:
            for cls, box in new_labels:
                f.write(f"{cls} "+" ".join(f"{v:.6f}" for v in box)+"\n")
        manifest.append((p.name,kind,operation,amount,len(new_labels)))
    with (NEW / "val_orientation_manifest.csv").open("w",newline="",encoding="utf-8-sig") as f:
        wr=csv.writer(f);wr.writerow(("source_file","kind","operation","rotation_ccw_deg","instances"));wr.writerows(manifest)
    if len(manifest) != 300 or sum(row[4] for row in manifest) != 600:
        raise AssertionError("Expected 300 Val pictures and 600 labels")
    # Visual review sheet: show every aligned single card with its updated box.
    single_photos = sorted(p for p in images_in(idir) if p.stem.split("_")[1] == "single")
    if len(single_photos) != 100:
        raise AssertionError(f"Expected 100 single Val photos, got {len(single_photos)}")
    thumbs = []
    for p in single_photos:
        image = load_image(p)
        row = read_labels(ldir / (p.stem + ".txt"))[0]
        _, (cx,cy,bw,bh) = row
        H,W = image.shape[:2]
        cv2.rectangle(image,(int((cx-bw/2)*W),int((cy-bh/2)*H)),
                      (int((cx+bw/2)*W),int((cy+bh/2)*H)),(0,255,255),3)
        tile = cv2.resize(image,(240,180),interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile,(0,0),(240,24),(16,16,16),-1)
        cv2.putText(tile,p.stem.split("_")[0]+" "+f"{row[0]+1:03d}",
                    (8,18),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
        thumbs.append(tile)
    overview = np.vstack([np.hstack(thumbs[i:i+10]) for i in range(0,100,10)])
    preview_dir = NEW / "previews"
    preview_dir.mkdir(exist_ok=True)
    save_png(preview_dir / "val_single_all100_review.png",overview)
    print(f"Review all single Val orientations: {preview_dir / 'val_single_all100_review.png'}")
    print("Val READY: 100 single cards geometrically aligned, 200 multi rotated; 600 labels")
    print("WARNING: check all Val images for text direction; geometry cannot resolve 90 vs 270.")


def assemble():
    expected=(TOP / "images/train", VIDEO / "images/train", SYNTH / "images/train")
    quantities=(12600,21000,800)
    for folder,n in zip(expected, quantities):
        if len(images_in(folder)) != n:
            raise ValueError(f"Train missing: {folder}, expected {n}")
    if len(images_in(NEW / "images/val")) != 300:
        raise ValueError("Val missing")
    lines=["# 100 classes; original top data reused; all stage4 data is separate.",
           f"path: '{NEW.as_posix()}'", "train:"]
    lines += [f"  - '{p.resolve().as_posix()}'" for p in expected]
    lines += ["val: images/val","nc: 100","names:"]
    lines += [f"  {cls}: '{cls+1:03d}'" for cls in range(100)]
    (NEW / "data.yaml").write_text("\n".join(lines)+"\n",encoding="utf-8")
    with (NEW / "build_summary.csv").open("w",newline="",encoding="utf-8-sig") as f:
        wr=csv.writer(f);wr.writerow(("split","kind","images","instances"))
        wr.writerows([("train","top",12600,12600),("train","video",21000,21000),
                      ("train","synthetic",800,2800),("val","single+2+3",300,600)])
    print(f"DATASET READY: {NEW / 'data.yaml'}")
    print("Train=34400 images / 36400 card instances; Val=300 images / 600 instances")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build",action="store_true")
    args=ap.parse_args()
    safe_new(VIDEO);safe_new(SYNTH);safe_new(NEW)
    if not (TOP / "images/train").is_dir():
        raise FileNotFoundError(f"Existing 100-class top Train required: {TOP}")
    groups=check_counts(None)
    oblique=verify_sources()
    val=verify_old_dataset()
    top_sources=check_sources()
    cutouts,frame=source_cutouts(top_sources)
    short,long,reference=measure_h03_card_size()
    if frame != reference:
        raise ValueError("h03 reference frame does not match source frame")
    print(f"100 classes verified. Frame={frame[1]}x{frame[0]} h03 size={short}x{long}")
    print("Synthetic class balance per card: two=4, three=6, horizontal4=8, vertical5=10, total=28")
    print("Video orientations: each class 5 source frames at 90, 5 at 270; +/-15 deg, three scales")
    print("Val: single (random tilt -> 90/270 axis within 10 deg); multi whole-photo quarter rotations")
    print("IMPORTANT: Manual visual confirmation of actual text direction is required.")
    print(f"New output: {NEW}")
    if not args.build:
        print("DRY RUN ONLY; no output created. Use --build after checking all source photos.")
        return
    build_video(oblique)
    build_synthetic(cutouts,frame,short,long,groups)
    build_validation(val)
    assemble()


if __name__=="__main__":
    main()

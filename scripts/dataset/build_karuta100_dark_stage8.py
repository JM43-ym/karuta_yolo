from pathlib import Path
import argparse
import csv
import re
import shutil
import tempfile
import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
COLORS = ("blue20", "green20", "orange20", "pink20", "yellow20")
EXT = {".png", ".jpg", ".jpeg", ".bmp"}
def natural(p):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", str(p))]
def images(p):
    return sorted((x for x in p.rglob("*") if x.is_file() and x.suffix.lower() in EXT), key=natural)
def require(condition, message):
    if not condition:
        raise ValueError(message)
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True, help="Existing 100-class dataset data.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "data/datasets/karuta100_oriented90_270_complete_stage8_lr270")
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    base = args.base.resolve()
    out = args.output.resolve()
    cfg = yaml.safe_load(base.read_text(encoding="utf-8-sig"))
    names = cfg["names"]
    require(len(names) == 100 and (not isinstance(names, dict) or set(names) == set(range(100))), "Expected 100 classes")
    root = ROOT / "data/datasets"
    expected = [
        root / "karuta100_top_rot90_270_pm10_h03_stage1/images/train",
        root / "karuta100_video_oriented90_270_stage4/images/train",
        root / "karuta100_synthetic_oriented90_270_stage6/images/train",
        root / "karuta100_oriented90_270_complete_stage7_lr270/images/train",
    ]
    val = root / "karuta100_oriented90_270_complete_stage4/images/val"
    def resolve(p):
        p = Path(p)
        return (p if p.is_absolute() else base.parent / p).resolve()
    require(isinstance(cfg.get("train"), list) and [resolve(p) for p in cfg["train"]] == [p.resolve() for p in expected], "Unexpected Stage7 train references")
    require(resolve(cfg["val"]) == val.resolve(), "Unexpected Stage7 val reference")
    require(not cfg.get("test"), "Unexpected test reference")
    require(not out.exists(), f"Output exists: {out}")
    for folder,count in zip(expected+[val], [12600,21000,800,1000,300]):
        require(len(images(folder)) == count, f"Expected {count} images: {folder}")
        require((folder.parent.parent / "labels" / folder.name).is_dir(), f"Missing labels: {folder}")
    plan = []
    seen = set()
    for color in COLORS:
        raw = ROOT / "data/raw" / color / "train/single/oblique/extracted/h01_s01"
        ann = ROOT / "data/annotations/video_frames" / color / "h01_s01/near_front_15"
        by_direction = {}
        for direction in ("FB", "LR"):
            folder = raw / direction / "near_front_15"
            groups = {}
            for p in images(folder):
                m = re.search(r"(?:^|[_-])card[_-]?(\d{3})(?!\d)", str(p.relative_to(folder)), re.I)
                require(m is not None, f"Unknown card: {p}")
                groups.setdefault(int(m.group(1)), []).append(p)
            require(len(groups) == 20, f"{color}/{direction}: expected 20 cards")
            by_direction[direction] = groups
        require(set(by_direction["FB"]) == set(by_direction["LR"]), f"Card mismatch: {color}")
        for card in sorted(by_direction["FB"]):
            require(card not in seen and 1 <= card <= 100, f"Duplicate/invalid card {card}")
            seen.add(card)
            for direction in ("FB", "LR"):
                candidates = by_direction[direction][card]
                require(len(candidates) == 5, f"{color}/{card}/{direction}: expected 5 images")
                p = candidates[2]
                label_dir = ann / (direction + "_annotated") / "labels"
                matches = list(label_dir.rglob(p.stem + ".txt"))
                require(len(matches) == 1, f"Missing or ambiguous label: {p}")
                label = matches[0]
                rows = label.read_text(encoding="utf-8-sig").split()
                require(len(rows) == 5 and int(rows[0]) == card - 1, f"Invalid class or label: {label}")
                x,y,w,h = map(float, rows[1:])
                require(0 < w <= 1 and 0 < h <= 1 and 0 <= x-w/2+1e-6 and x+w/2 <= 1+1e-6 and 0 <= y-h/2+1e-6 and y+h/2 <= 1+1e-6, f"Invalid box: {label}")
                plan.append((color,card,direction,p,label))
    require(seen == set(range(1,101)) and len(plan)==200, "Expected 100 cards / 200 sources")
    train = [p for folder in expected for p in images(folder)]
    print(f"Output: {out}")
    print(f"Train: {len(train)} + 400 = {len(train)+400}")
    print("Val: 300 unchanged")
    if not args.build:
        print("Preflight passed. Add --build to create the dataset.")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="brightness_", dir=out.parent) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        for kind in ("images","labels"):
            (stage/kind/"train").mkdir(parents=True)
        with (stage/"brightness_manifest.csv").open("w",newline="",encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["color","card","direction","source","label","factor","rotation_deg","output","saturated_pixel_pct"])
            for color,card,direction,p,label in plan:
                img = cv2.imdecode(np.fromfile(p,dtype=np.uint8),cv2.IMREAD_COLOR)
                require(img is not None, f"Cannot decode {p}")
                label_text = label.read_text(encoding="utf-8-sig")
                if direction == "LR":
                    h, w = img.shape[:2]
                    matrix = cv2.getRotationMatrix2D(((w-1)/2, (h-1)/2), 270, 1.0)
                    cls, x, y, bw, bh = label_text.split()
                    x,y,bw,bh = map(float,(x,y,bw,bh))
                    corners = np.array([[ (x+dx*bw/2)*w-0.5, (y+dy*bh/2)*h-0.5] for dx in (-1,1) for dy in (-1,1)])
                    points = corners @ matrix[:,:2].T + matrix[:,2] + 0.5
                    lo, hi = points.min(axis=0), points.max(axis=0)
                    require(np.all(lo >= -1e-6) and np.all(hi <= np.array([w,h])+1e-6), f"Rotated box outside canvas: {p}")
                    center = (lo+hi)/2 / [w,h]
                    size = (hi-lo) / [w,h]
                    label_text = f"{cls} {center[0]:.8f} {center[1]:.8f} {size[0]:.8f} {size[1]:.8f}\n"
                    img = cv2.warpAffine(img, matrix, (w,h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=tuple(float(v) for v in np.median(img.reshape(-1,3),axis=0)))
                for n in range(8,10):
                    stem = f"brightness_card_{card:03d}_{direction}_x{n}"
                    result = np.clip(np.rint(img.astype(np.float32)*(n/10)),0,255).astype(np.uint8)
                    ok, encoded = cv2.imencode(".png",result)
                    require(ok, f"Cannot encode {stem}")
                    encoded.tofile(stage/"images/train"/(stem+".png"))
                    (stage/"labels/train"/(stem+".txt")).write_text(label_text,encoding="utf-8")
                    writer.writerow([color,card,direction,p,label,n/10,270 if direction == "LR" else 0,stem+".png",round(100*np.any(result==255,axis=2).mean(),4)])
        require(len(images(stage/"images/train")) == 400, "Unexpected train count")
        cfg["path"] = out.as_posix()
        cfg["train"] = [p.resolve().as_posix() for p in expected] + [(out/"images/train").as_posix()]
        cfg["val"] = val.resolve().as_posix()
        (stage/"data.yaml").write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False),encoding="utf-8")
        stage.rename(out)
    print(f"Created: {out / 'data.yaml'}")
if __name__ == "__main__":
    main()

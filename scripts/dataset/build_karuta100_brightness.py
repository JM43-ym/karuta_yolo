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
    parser.add_argument("--output", type=Path, default=ROOT / "data/datasets/karuta100_brightness")
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    base = args.base.resolve()
    out = args.output.resolve()
    cfg = yaml.safe_load(base.read_text(encoding="utf-8-sig"))
    names = cfg["names"]
    require(len(names) == 100 and (not isinstance(names, dict) or set(names) == set(range(100))), "Expected 100 classes")
    src = Path(cfg.get("path") or base.parent)
    if not src.is_absolute():
        src = base.parent / src
    src = src.resolve()
    require(not out.exists() and not out.is_relative_to(src) and not src.is_relative_to(out), "Output must be new and separate")
    require(cfg.get("train") == "images/train" and cfg.get("val") == "images/val", "Expected standard images/train and images/val layout; inspect YAML")
    require(not cfg.get("test") or cfg["test"] == "images/test", "Nonstandard test path; inspect YAML")
    for split in ("train", "val", "test"):
        if split == "test" and not cfg.get("test"):
            continue
        require((src / "images" / split).is_dir() and (src / "labels" / split).is_dir(), f"Missing {split} folders")
        require(bool(images(src / "images" / split)), f"Empty {split}")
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
    train = images(src / "images/train")
    existing = {p.stem for p in train}
    for color,card,direction,p,label in plan:
        for n in range(11,16):
            stem = f"brightness_card_{card:03d}_{direction}_x{n}"
            require(stem not in existing and not (src/"labels/train"/(stem+".txt")).exists(), f"Collision: {stem}")
    print(f"Base: {src}\nOutput: {out}\nTrain: {len(train)} + 1000 = {len(train)+1000}\nVal: {len(images(src/'images/val'))} unchanged")
    if not args.build:
        print("Preflight passed. Add --build to create the dataset.")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="brightness_", dir=out.parent) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        for kind in ("images","labels"):
            shutil.copytree(src/kind, stage/kind, ignore=shutil.ignore_patterns("*.cache"))
        with (stage/"brightness_manifest.csv").open("w",newline="",encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["color","card","direction","source","label","factor","output","saturated_pixel_pct"])
            for color,card,direction,p,label in plan:
                img = cv2.imdecode(np.fromfile(p,dtype=np.uint8),cv2.IMREAD_COLOR)
                require(img is not None, f"Cannot decode {p}")
                for n in range(11,16):
                    stem = f"brightness_card_{card:03d}_{direction}_x{n}"
                    result = np.clip(np.rint(img.astype(np.float32)*(n/10)),0,255).astype(np.uint8)
                    ok, encoded = cv2.imencode(".png",result)
                    require(ok, f"Cannot encode {stem}")
                    encoded.tofile(stage/"images/train"/(stem+".png"))
                    shutil.copyfile(label,stage/"labels/train"/(stem+".txt"))
                    writer.writerow([color,card,direction,p,label,n/10,stem+".png",round(100*np.any(result==255,axis=2).mean(),4)])
        require(len(images(stage/"images/train")) == len(train)+1000, "Unexpected train count")
        cfg["path"] = out.as_posix()
        (stage/"data.yaml").write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False),encoding="utf-8")
        stage.rename(out)
    print(f"Created: {out / 'data.yaml'}")
if __name__ == "__main__":
    main()

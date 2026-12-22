from pathlib import Path
import argparse
import csv
import re
from datetime import datetime
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--color", choices=["blue20","green20","orange20","pink20","yellow20"], default="green20")
parser.add_argument("--count", type=int, default=1, help="Number of distinct cards")
args = parser.parse_args()
if args.count < 1:
    parser.error("--count must be positive")
base = ROOT / "data" / "raw" / args.color / "train" / "single" / "oblique" / "extracted" / "h01_s01"
def natural_key(p):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", str(p))]
groups = {}
for direction in ("FB", "LR"):
    folder = base / direction / "near_front_15"
    if not folder.is_dir():
        parser.error(f"Missing folder: {folder}")
    for p in sorted(folder.rglob("*"), key=natural_key):
        if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
            continue
        m = re.search(r"(?:^|[_-])card[_-]?(\d{3})(?!\d)", str(p.relative_to(folder)), re.I)
        if not m:
            parser.error(f"Cannot identify card number: {p.name}")
        groups.setdefault(m.group(1), {}).setdefault(direction, []).append(p)
if not groups:
    parser.error("No images found")
selected = []
for card in sorted(groups)[:args.count]:
    for direction in ("FB", "LR"):
        candidates = groups[card].get(direction, [])
        if len(candidates) != 5:
            parser.error(f"Card {card} {direction}: expected 5 images, found {len(candidates)}")
        selected.append((card, direction, candidates[2], candidates))
out = ROOT / "runs" / "brightness_test" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
out.mkdir(parents=True)
with (out / "selection.csv").open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["card", "direction", "selected", "method", "candidate_1", "candidate_2", "candidate_3", "candidate_4", "candidate_5"])
    for card, direction, path, candidates in selected:
        writer.writerow([card, direction, str(path), "middle_in_natural_filename_order_unverified", *map(str, candidates)])
for card, direction, path, candidates in selected:
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read {path}")
    dest = out / f"card_{card}_{direction}"
    dest.mkdir(exist_ok=True)
    panels = []
    with (dest / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["factor", "nominal_lux", "saturated_pixel_pct", "newly_saturated_pixel_pct"])
        original_sat = np.any(img == 255, axis=2)
        for n in range(10, 16):
            factor = n / 10
            result = np.clip(np.rint(img.astype(np.float32) * factor), 0, 255).astype(np.uint8)
            sat = np.any(result == 255, axis=2)
            writer.writerow([factor, round(608*factor, 1), round(100*sat.mean(), 4), round(100*(sat & ~original_sat).mean(), 4)])
            ok, encoded = cv2.imencode(".png", result)
            if not ok:
                raise IOError("PNG encoding failed")
            encoded.tofile(dest / f"brightness_{factor:.1f}.png")
            w = 480
            h = round(img.shape[0] * w / img.shape[1])
            thumb = cv2.resize(result, (w, h), interpolation=cv2.INTER_AREA)
            panel = cv2.copyMakeBorder(thumb, 36, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255,255,255))
            cv2.putText(panel, f"x{factor:.1f} | nominal {608*factor:.0f} lx", (8,25), cv2.FONT_HERSHEY_SIMPLEX, .65, (0,0,0), 1, cv2.LINE_AA)
            panels.append(panel)
    comparison = np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:])])
    cv2.imencode(".png", comparison)[1].tofile(dest / "comparison.png")
    print(f"{path} -> {dest}")

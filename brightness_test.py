from pathlib import Path
import argparse
import csv
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--source", type=Path, help="near_front_15 image or directory")
parser.add_argument("--count", type=int, default=1)
args = parser.parse_args()
if args.count < 1:
    parser.error("--count must be positive")
source = args.source
if source is None:
    dirs = sorted(p for p in ROOT.rglob("near_front_15") if p.is_dir())
    if len(dirs) != 1:
        parser.error("Specify --source explicitly. Candidates: " + str(dirs))
    source = dirs[0]
if not source.is_absolute():
    source = ROOT / source
if not source.exists():
    parser.error(f"Source not found: {source}")
images = [source] if source.is_file() else sorted(p for p in source.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})
if not images:
    parser.error("No images found")
out = ROOT / "runs" / "brightness_test"
out.mkdir(parents=True, exist_ok=True)
for i, path in enumerate(images[:args.count]):
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read {path}")
    dest = out / f"{i+1:03d}_{path.stem}"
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

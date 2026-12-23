"""Predict mixed-color 100-card Test photos with visible color, card ID, prefix and confidence.

Run after training completes:
 uv run --no-sync python scripts/inference/predict_karuta100.py --model runs/karuta100/trial_rgb_b32_960/weights/best.pt

Outputs new runs/karuta100_labeled/<name>/spaced/{images,predictions.csv}.
No Test labels are assumed; this is visual inspection, not accuracy scoring.
"""
from __future__ import annotations
import argparse
import csv
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from inference.predict_green20 import RuntimePreprocessPredictor, select_font
from inference.prediction_filter import select_indices

ROOT = Path(__file__).resolve().parents[2]
COLORS = ("green", "blue", "pink", "yellow", "orange")
COLOR_NAMES = {"green": "緑", "blue": "青", "pink": "桃", "yellow": "黄", "orange": "橙"}
# RGB bbox colors (color identity is metadata, not an additional model prediction).
BORDER = {"green": (38, 204, 83), "blue": (62, 157, 255),
          "pink": (255, 104, 178), "yellow": (255, 215, 55),
          "orange": (255, 145, 53)}


def read_mapping():
    result = {}
    for color in COLORS:
        path = ROOT / "data/metadata" / f"{color}20_cards.csv"
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != 20:
            raise ValueError(f"Expected 20 cards: {path}")
        for row in rows:
            cid = int(row["card_id"])
            if cid in result:
                raise ValueError(f"Duplicate card ID {cid}")
            result[cid] = (color, row["decision_prefix"])
    if set(result) != set(range(1, 101)):
        raise ValueError("Metadata must cover all IDs 1..100 exactly once")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path,
                    default=ROOT / "runs/karuta100/trial_rgb_b32_960/weights/best.pt")
    ap.add_argument("--source", type=Path,
                    default=ROOT / "data/raw/karuta100/test/multi/spaced")
    ap.add_argument("--name", default="trial_rgb_b32_960")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0")
    ap.add_argument("--input-filter", choices=("none","rgb","gray"), default="rgb")
    ap.add_argument("--max-cards", type=int, default=20)
    args = ap.parse_args()
    return _predict(args)


def _predict(args):
    model_path = (args.model if args.model.is_absolute() else ROOT / args.model).resolve()
    source = (args.source if args.source.is_absolute() else ROOT / args.source).resolve()
    if not model_path.is_file():
        ap.error(f"Model not found: {model_path}")
    if not source.is_dir():
        ap.error(f"Test image directory not found: {source}")
    if args.max_cards < 1 or not 0 < args.conf < 1:
        ap.error("Invalid confidence or max cards")
    if not args.name or not re.fullmatch(r"[a-zA-Z0-9_-]+", args.name):
        ap.error("Use a simple run name")
    output = ROOT / "runs/karuta100_labeled" / args.name / "spaced"
    if output.exists():
        ap.error(f"Output already exists; use a different --name: {output}")
    mapping = read_mapping()
    out_images = output / "images"
    out_images.mkdir(parents=True)
    font = select_font(25)
    model = YOLO(str(model_path))
    if len(model.names) != 100:
        raise ValueError(f"Expected YOLO 100 classes; model has {len(model.names)}")
    predictor = None
    if args.input_filter != "none":
        RuntimePreprocessPredictor.MODE = args.input_filter
        predictor = RuntimePreprocessPredictor
    kwargs = dict(source=str(source), imgsz=args.imgsz, conf=args.conf,
                  device=args.device, verbose=False, stream=True)
    if predictor:
        kwargs["predictor"] = predictor
    records = []
    timings = []
    count_images = 0
    for result in model.predict(**kwargs):
        tick = time.perf_counter()
        name = Path(result.path).name
        count_images += 1
        bxs = list(result.boxes) if result.boxes is not None else []
        positions = [tuple(float(x) for x in box.xyxy[0].tolist()) for box in bxs]
        confs = [float(box.conf.item()) for box in bxs]
        kept = select_indices(positions, confs, max_cards=args.max_cards,
                              iou_threshold=0.55, coverage_threshold=0.80)
        filter_ms = (time.perf_counter() - tick) * 1000
        tick = time.perf_counter()
        image = Image.fromarray(cv2.cvtColor(result.orig_img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(image)
        for idx in kept:
            box = bxs[idx]
            cls = int(box.cls.item())
            card_id = cls + 1
            color, prefix = mapping[card_id]
            conf = confs[idx]
            x0, y0, x1, y1 = positions[idx]
            outline = BORDER[color]
            # Dark under-stroke helps the yellow and pink boxes stand out.
            draw.rectangle((x0, y0, x1, y1), outline=(0, 0, 0), width=6)
            draw.rectangle((x0, y0, x1, y1), outline=outline, width=3)
            label = f"{COLOR_NAMES[color]} {card_id:03d} ({prefix}) {conf:.1%}"
            if font is not None:
                tx, ty = max(0, int(x0)), max(0, int(y0)-32)
                bb = draw.textbbox((tx,ty), label, font=font)
                draw.rectangle((bb[0]-3, bb[1]-2, bb[2]+3, bb[3]+2), fill=(0,0,0))
                draw.text((tx,ty), label, fill=(255,255,255), font=font)
            records.append({"image":name, "color":COLOR_NAMES[color],
                            "card_id":f"{card_id:03d}", "decision_prefix":prefix,
                            "confidence":f"{conf:.5f}", "x0":round(x0,1),
                            "y0":round(y0,1), "x1":round(x1,1), "y1":round(y1,1)})
        drawing_ms = (time.perf_counter() - tick) * 1000
        tick = time.perf_counter()
        image.save(out_images / (Path(name).stem + "_pred.png"))
        save_ms = (time.perf_counter() - tick) * 1000
        speed = result.speed
        row = {"image": name}
        for key in ("preprocess", "inference", "postprocess"):
            row[key + "_ms"] = float(speed[key])
        row["yolo_total_ms"] = sum(row[k + "_ms"] for k in ("preprocess", "inference", "postprocess"))
        row.update(card_filter_ms=filter_ms, drawing_ms=drawing_ms, save_ms=save_ms)
        row["measured_total_ms"] = row["yolo_total_ms"] + filter_ms + drawing_ms + save_ms
        timings.append(row)
        print(f"{name}: raw={len(bxs)}, kept={len(kept)}")
        print("  " + " | ".join(f"{k}={v:.3f}" for k,v in row.items() if k != "image"))
    if count_images == 0:
        raise ValueError(f"No images predicted from {source}")
    with (output / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["image","color","card_id","decision_prefix","confidence","x0","y0","x1","y1"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    fields = list(timings[0])
    with (output / "timing.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: round(v, 4) if isinstance(v, float) else v for k,v in row.items()} for row in timings)
    summary = []
    print("Timing summary (ms/image):")
    for key in fields[1:]:
        values = [row[key] for row in timings]
        stats = {"stage": key, "mean_ms": sum(values)/len(values), "min_ms": min(values), "max_ms": max(values), "count": len(values)}
        summary.append(stats)
        print(f"  {key}: mean={stats['mean_ms']:.3f}, min={stats['min_ms']:.3f}, max={stats['max_ms']:.3f}")
    with (output / "timing_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print("Timing excludes model initialization, warmup, image loading and unmeasured overhead; drawing includes record assembly.")
    print(f"READY: {count_images} images; {len(records)} selected detections")
    print(f"Results: {output}")
    print("Test is not annotated; compare predictions visually, not as measured accuracy.")
    return {"model":str(model_path),"source":str(source),"output":str(output),"imgsz":args.imgsz,"conf":args.conf,"input_filter":args.input_filter,"max_cards":args.max_cards,"images_processed":count_images,"detections_selected":len(records)}


def run_with_history():
    """Append a record to shared prediction_history.csv even on failed runs."""
    from inference.prediction_history import append_record, HISTORY
    started = datetime.now().astimezone()
    tick = time.perf_counter()
    run_id = "predict_" + started.strftime("%Y%m%d_%H%M%S_%f")
    result = {}
    error = ""
    status = "running"
    try:
        result = main()
        status = "completed"
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        finished = datetime.now().astimezone()
        secs = round(time.perf_counter() - tick, 2)
        h,rem=divmod(int(round(secs)),3600)
        m,s=divmod(rem,60)
        record = {
            "run_id":run_id, "activity":"YOLO100推論", "status":status,
            "started_at":started.isoformat(timespec="seconds"),
            "finished_at":finished.isoformat(timespec="seconds"),
            "elapsed_hms":f"{h:02d}:{m:02d}:{s:02d}",
            "elapsed_seconds":secs, "geometry_enabled":False,
            "command":" ".join(sys.argv),
            "error":error,
        }
        record.update(result)
        try:
            append_record(record)
            print(f"Prediction history: {HISTORY}")
        except Exception as exc:
            print(f"WARNING: could not write prediction history: {exc}",file=sys.stderr)


if __name__ == "__main__":
    run_with_history()

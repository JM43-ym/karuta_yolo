"""Train YOLO11 100 classes using the completed three-stage Train + 300 Val dataset.

Example:
 uv run --no-sync python scripts/training/train_karuta100.py --name trial_rgb_b32_960

Never overwrites prior training. Recording metadata stays in the run directory.
The custom tensor filter is applied consistently to Train and Val.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
from training.train_green20 import RuntimePreprocessTrainer, RuntimePreprocessValidator

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data/datasets/karuta100_complete_h03_val300/data.yaml"
PROJECT = ROOT / "runs/karuta100"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--input-filter", choices=("none", "rgb", "gray"), default="rgb")
    ap.add_argument("--name", default="trial_rgb_b32_960")
    ap.add_argument("--cache", choices=("false", "ram", "disk"), default="false")
    args = ap.parse_args()
    data = (args.data if args.data.is_absolute() else ROOT / args.data).resolve()
    if not data.is_file():
        ap.error(f"Dataset not found: {data}")
    if args.epochs < 1 or args.batch < 1 or args.imgsz < 32:
        ap.error("Invalid epochs, batch or imgsz")
    if args.workers != 0 and args.input_filter != "none":
        ap.error("Runtime preprocessing requires --workers 0")
    if not args.name or args.name in (".", "..") or "/" in args.name or "\\" in args.name:
        ap.error("Use a simple unique run name")
    run = PROJECT / args.name
    if run.exists():
        ap.error(f"Refusing to overwrite existing experiment: {run}")
    PROJECT.mkdir(parents=True, exist_ok=True)

    args_record = {
        "dataset": str(data), "model": args.model, "epochs": args.epochs,
        "batch": args.batch, "imgsz": args.imgsz, "device": args.device,
        "workers": args.workers, "input_filter": args.input_filter,
        "augmentations": "All random geometric/HSV/mosaic/mixup/flip augmentations disabled",
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "ultralytics": ultralytics.__version__,
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "status": "started",
    }
    print("Training 100 classes. Test images are excluded from data.yaml.")
    print("Train 34400 images / Val 300 images (600 cards), per dataset build.")
    print("Train weights/output:", run)
    model = YOLO(args.model)
    train_params = dict(
        data=str(data), epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
        device=args.device, workers=args.workers,
        project=str(PROJECT), name=args.name, exist_ok=False,
        cache=False if args.cache == "false" else args.cache,
        fliplr=0.0, flipud=0.0, degrees=0.0, shear=0.0,
        perspective=0.0, translate=0.0, scale=0.0,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, mosaic=0.0,
        mixup=0.0, copy_paste=0.0,
    )
    if args.input_filter != "none":
        RuntimePreprocessTrainer.MODE = args.input_filter
        RuntimePreprocessValidator.MODE = args.input_filter
        train_params["trainer"] = RuntimePreprocessTrainer
    try:
        model.train(**train_params)
        args_record["status"] = "completed"
        metric = getattr(model, "metrics", None)
        if metric is not None and getattr(metric, "results_dict", None):
            args_record["metrics"] = {
                k: float(v) for k, v in metric.results_dict.items()
            }
    except BaseException as exc:
        args_record["status"] = ("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed")
        args_record["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        args_record["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        run.mkdir(parents=True, exist_ok=True)
        (run / "experiment_info.json").write_text(
            json.dumps(args_record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("Experiment:", run)
        print("Status:", args_record["status"])
        print("Best weights:", run / "weights/best.pt")
        try:
            from training.karuta100_history import restore_training
            restore_training(run, apply=True)
        except Exception as history_error:
            print(f"WARNING: Shared training history not updated: {history_error}", file=sys.stderr)


if __name__ == "__main__":
    main()

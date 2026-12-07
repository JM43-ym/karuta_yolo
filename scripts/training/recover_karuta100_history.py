"""Restore 100-class Train and prior Test prediction logs without re-running GPU jobs.

Safe default is DRY RUN. --apply writes only to shared history CSV tables.
Reads existing experiment_info.json, args.yaml, results.csv, predictions.csv.
The original Trial output folders are NOT modified and are NOT log destinations.
Unknown timestamps and timings remain blank.

  uv run --no-sync python scripts/training/recover_karuta100_history.py
  uv run --no-sync python scripts/training/recover_karuta100_history.py --apply
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

SCRIPTS=Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0,str(SCRIPTS))

from training.karuta100_history import ROOT, RUNS, restore_training
from inference.prediction_history import HISTORY, load_history, append_record

DEFAULT_TRAIN=RUNS/"trial_rgb_b32_960"
DEFAULT_PRED=ROOT/"runs/karuta100_labeled/trial_rgb_b32_960/spaced"
DEFAULT_SOURCE=ROOT/"data/raw/karuta100/test/multi/spaced"


def prediction_recovery(folder: Path, *, source: Path, model: Path, conf: str, apply: bool):
    folder=folder.resolve()
    allowed=(ROOT/"runs/karuta100_labeled").resolve()
    if allowed not in folder.parents:
        raise ValueError(f"Only results under {allowed} can be recovered: {folder}")
    csv_file=folder/"predictions.csv"
    if not csv_file.is_file():
        print(f"No saved prediction CSV: {csv_file} (skipped)")
        return
    with csv_file.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    images_dir=folder/"images"
    files=sorted(images_dir.glob("*_pred.png")) if images_dir.is_dir() else []
    if not files:
        print("NOTE: No saved *_pred.png files found; image count is not verifiable")
    run_id="recovered_karuta100_"+folder.parent.name+"_"+folder.name
    matches=[r for r in load_history() if r.get("run_id")==run_id or (
        r.get("output") and Path(r["output"]).resolve()==folder)]
    print(f"\nPrediction: {folder}")
    print(f"  results CSV entries={len(rows)}, pred images={len(files)}; confidence={conf or 'unknown'}")
    if matches:
        print("  ALREADY PRESENT in prediction_history.csv; leaving unchanged")
        return
    record={
        "run_id":run_id,"activity":"YOLO100推論","status":"results_found",
        "started_at":"","finished_at":"","elapsed_hms":"","elapsed_seconds":"",
        "model":str(model) if model.is_file() else "",
        "source":str(source) if source.is_dir() else "",
        "output":str(folder),"imgsz":"","conf":conf,
        "input_filter":"","geometry_enabled":"False","max_cards":"",
        "images_processed":len(files) if files else "",
        "detections_selected":len(rows),
        "record_origin":"recovered_from_prediction_csv",
        "command":"","error":"",
    }
    if apply:
        append_record(record)
        print(f"  SAVED: {HISTORY}")
    else:
        print("  DRY RUN: history not changed")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apply",action="store_true")
    ap.add_argument("--training-dir",type=Path,default=DEFAULT_TRAIN)
    ap.add_argument("--prediction-dir",type=Path,default=DEFAULT_PRED)
    ap.add_argument("--conf",default="",help="Only set if verified from the ORIGINAL invocation, e.g. 0.25")
    args=ap.parse_args()
    train=(args.training_dir if args.training_dir.is_absolute() else ROOT/args.training_dir)
    prediction=(args.prediction_dir if args.prediction_dir.is_absolute() else ROOT/args.prediction_dir)
    if args.conf and (not 0<float(args.conf)<1):
        ap.error("--conf must be in (0, 1)")
    restore_training(train,apply=args.apply)
    prediction_recovery(prediction,source=DEFAULT_SOURCE,model=train/"weights/best.pt",
                        conf=args.conf,apply=args.apply)
    if not args.apply:
        print("\nDry run complete. Re-run with --apply to write both history CSVs.")
    else:
        print("\nHistory restoration completed; no training or inference rerun.")


if __name__=="__main__":
    main()

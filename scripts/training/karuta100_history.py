"""Restore/log karuta100 training in shared runs/experiment_logs/training_history.csv.

Uses only files actually found in a training run. Unknown times/metrics stay blank.
Existing records are preserved, and restoration for the same run is idempotent.
"""
from __future__ import annotations

import csv
import json
import os
import re
import tempfile
from pathlib import Path

import yaml

ROOT=Path(__file__).resolve().parents[2]
HISTORY=ROOT/"runs/experiment_logs/training_history.csv"
RUNS=ROOT/"runs/karuta100"

def _read_csv(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig",newline="") as handle:
        return list(csv.DictReader(handle))

def _atomic_csv(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    old_header=[]
    if path.is_file():
        with path.open(encoding="utf-8-sig",newline="") as f:
            old_header=next(csv.reader(f),[])
    header=list(dict.fromkeys(old_header+[k for row in rows for k in row]))
    temp=None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8-sig",newline="",dir=path.parent,
                                         prefix=".training_history_",suffix=".tmp",delete=False) as f:
            temp=Path(f.name)
            writer=csv.DictWriter(f,fieldnames=header)
            writer.writeheader()
            writer.writerows(rows)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp,path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)

def _metric(row, *keys):
    for key in keys:
        v=row.get(key,"")
        if v not in (None,""):
            return v
    return ""

def restore_training(run: Path, *, apply: bool=False):
    run=run.resolve()
    if RUNS.resolve() not in run.parents:
        raise ValueError(f"Only 100-class run paths under {RUNS} are accepted: {run}")
    if not run.is_dir():
        raise FileNotFoundError(run)
    info_file=run/"experiment_info.json"
    info=json.loads(info_file.read_text(encoding="utf-8")) if info_file.is_file() else {}
    args_file=run/"args.yaml"
    saved=yaml.safe_load(args_file.read_text(encoding="utf-8")) if args_file.is_file() else {}
    if not isinstance(saved,dict):
        saved={}
    results=_read_csv(run/"results.csv")
    last={k.strip():v for k,v in results[-1].items()} if results else {}
    # Use model validation metrics from stored results where present.
    val=info.get("metrics") or {}
    if not isinstance(val,dict):
        val={}
    weights=run/"weights/best.pt"
    status=info.get("status") or ("completed" if weights.is_file() and results else "unknown")
    dataset=str(info.get("dataset") or saved.get("data") or "")
    params={"epochs_requested":info.get("epochs",saved.get("epochs","")),
            "batch":info.get("batch",saved.get("batch","")),
            "imgsz":info.get("imgsz",saved.get("imgsz","")),
            "input_filter":info.get("input_filter",""),
            "model":info.get("model",saved.get("model","")),
            "dataset":dataset}
    detail_stamp=str(info.get("started_at",""))[:19]
    detail_stamp=re.sub(r"[^0-9]","",detail_stamp)
    if len(detail_stamp)>=14:
        detail_name=f"{run.name}_{detail_stamp[:8]}_{detail_stamp[8:14]}"
    else:
        detail_name=f"{run.name}_recovered"
    detail_dir=HISTORY.parent/detail_name
    detail_file=detail_dir/"experiment.json"
    row={
        "experiment":run.name,
        "run_dir":str(run),
        "log_file":str(detail_file),
        "status":status,
        "started_at":info.get("started_at",""),
        "finished_at":info.get("finished_at",""),
        "elapsed_hms":"",
        "elapsed_seconds":"",
        "epochs_requested":params["epochs_requested"],
        "epochs_recorded":len(results) if results else "",
        "batch":params["batch"],
        "imgsz":params["imgsz"],
        "input_filter":params["input_filter"],
        "model":params["model"],
        "dataset":params["dataset"],
        "train_images":34400 if "karuta100_complete_h03_val300" in dataset else "",
        "val_images":300 if "karuta100_complete_h03_val300" in dataset else "",
        "val_instances":600 if "karuta100_complete_h03_val300" in dataset else "",
        "test_configured":"False" if "karuta100_complete_h03_val300" in dataset else "",
        "precision":_metric(val,"metrics/precision(B)") or _metric(last,"metrics/precision(B)"),
        "recall":_metric(val,"metrics/recall(B)") or _metric(last,"metrics/recall(B)"),
        "mAP50":_metric(val,"metrics/mAP50(B)") or _metric(last,"metrics/mAP50(B)"),
        "mAP50_95":_metric(val,"metrics/mAP50-95(B)") or _metric(last,"metrics/mAP50-95(B)"),
        "record_origin":"recovered_from_training_artifacts",
    }
    # Do not pretend an inferred duration is the measured runtime.
    print(f"\nTraining: {run.name}")
    print("  status:",status,"epochs:",row["epochs_recorded"],"start:",row["started_at"],"end:",row["finished_at"])
    print("  mAP50:",row["mAP50"],"mAP50-95:",row["mAP50_95"])
    rows=_read_csv(HISTORY)
    matches=[i for i,r in enumerate(rows)
             if (r.get("run_dir") and Path(r["run_dir"]).resolve()==run)
             or (r.get("experiment")==run.name and
                 ("karuta100" in (r.get("run_dir") or r.get("dataset") or r.get("log_file") or "")))]
    if matches:
        # Preserve the existing row and only fill missing fields from actual artifacts.
        prior=rows[matches[0]]
        changed={k:v for k,v in row.items() if v not in ("",None) and prior.get(k,"") in ("",None)}
        print(f"  EXISTING: fills {len(changed)} blank fields")
        if apply and changed:
            prior.update(changed)
    else:
        print("  NEW record will be added")
        if apply:
            rows.append(row)
    if apply:
        detail_dir.mkdir(parents=True,exist_ok=True)
        if not detail_file.exists():
            payload={"record_origin":"recovered_from_training_artifacts",
                     "run_dir":str(run),"original_experiment_info":info,
                     "saved_args":saved,"last_epoch_metrics":last,
                     "record":row}
            detail_file.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
            print("  DETAIL:",detail_file)
        _atomic_csv(HISTORY,rows)
        print("  SAVED:",HISTORY)
    else:
        print("  DRY RUN: no history changed")
    return row

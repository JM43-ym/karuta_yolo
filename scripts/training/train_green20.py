"""Train YOLO with pre-generated augmentations, no additional random transforms, and log results.

Example:
 uv run python scripts/train_green20.py --epochs 30 --batch 8 --imgsz 640 --name trial_06

Log: runs/experiment_logs/training_history.csv (one row per run)
Detailed log: runs/experiment_logs/<name>_<YYYYMMDD_HHMMSS>/experiment.json
Model/results: runs/green20/<name>/
Normal Ultralytics outputs (args.yaml, results.csv, best.pt) stay in run directory.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_SCRIPTS_DIR = _Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SCRIPTS_DIR))


import argparse
import csv
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO
from dataset.dataset_inventory import inventory

ROOT=Path(__file__).resolve().parents[2]

# Apply smoothing/grayscale to model input tensors at runtime, without editing PNG files.
# Train and Val both use the same preprocessing. Requires workers=0.
import torch.nn.functional as F
from copy import copy
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator


def _filter_batch_image(img, mode):
    """img: normalized RGB tensor [N,3,H,W], after YOLO letterboxing."""
    if mode == "none":
        return img
    if mode == "gray":
        rgb = img[:, :3]
        lum = (rgb[:, 0:1] * 0.299 + rgb[:, 1:2] * 0.587
               + rgb[:, 2:3] * 0.114)
        img = lum.repeat(1,3,1,1)
    # OpenCV blur equivalent inside the model pipeline: 3x3 mean, border replicate.
    img = F.avg_pool2d(F.pad(img,(1,1,1,1), mode="replicate"),kernel_size=3,stride=1)
    return img


class RuntimePreprocessValidator(DetectionValidator):
    MODE = "rgb"

    def preprocess(self, batch):
        batch = super().preprocess(batch)
        batch["img"] = _filter_batch_image(batch["img"],self.MODE)
        return batch


class RuntimePreprocessTrainer(DetectionTrainer):
    MODE = "rgb"

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        batch["img"] = _filter_batch_image(batch["img"],self.MODE)
        return batch

    def get_validator(self):
        self.loss_names = "box_loss", "cls_loss", "dfl_loss"
        return RuntimePreprocessValidator(
            self.test_loader,save_dir=self.save_dir,args=copy(self.args),
            _callbacks=self.callbacks
        )



def timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def main() -> None:
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,default=ROOT/"data/datasets/green20_v3/data.yaml")
    ap.add_argument("--model",default="yolo11n.pt")
    ap.add_argument("--epochs",type=int,default=30)
    ap.add_argument("--batch",type=int,default=8)
    ap.add_argument("--imgsz",type=int,default=640)
    ap.add_argument("--device",default="0")
    ap.add_argument("--workers",type=int,default=0)
    ap.add_argument("--input-filter",choices=("none","rgb","gray"),default="none",
                    help="Input-time 3x3 mean filter, with optional RGB-to-gray conversion")
    ap.add_argument("--name",default="trial_06",help="YOLO results folder name (no timestamp)")
    args=ap.parse_args()
    data=args.data.resolve()
    if not data.is_file():
        ap.error(f"Missing data.yaml: {data}")
    if args.input_filter!="none" and args.workers != 0:
        ap.error("Use --workers 0 for input-time preprocessing")
    if args.epochs<1 or args.batch<1 or args.imgsz<32:
        ap.error("Invalid epochs, batch or imgsz")
    dataset_stats=inventory(data)
    train_count=dataset_stats["splits"].get("train",{}).get("images",0)
    if train_count not in (4320, 8520):
        print(f"NOTE: Dataset contains {train_count} train images; check against your experiment plan.")
    run_project=ROOT/"runs/green20"
    log_dir=ROOT/"runs/experiment_logs"
    log_dir.mkdir(parents=True,exist_ok=True)
    run_name=args.name
    run_dir=run_project/run_name
    if run_dir.exists():
        ap.error(f"Run folder already exists: {run_dir}. Choose a new --name to avoid overwriting a trained model.")
    detail_dir=log_dir/f"{args.name}_{datetime.now().astimezone():%Y%m%d_%H%M%S}"
    detail_dir.mkdir(parents=True,exist_ok=False)
    log_file=detail_dir/"experiment.json"
    params=dict(input_filter=args.input_filter,model=args.model,data=str(data),epochs=args.epochs,batch=args.batch,
                imgsz=args.imgsz,device=args.device,workers=args.workers,
                project=str(run_project),name=run_name,
                fliplr=0.0,flipud=0.0,degrees=0.0,shear=0.0,perspective=0.0,
                scale=0.0,translate=0.0,hsv_h=0.0,hsv_s=0.0,hsv_v=0.0,
                mosaic=0.0,mixup=0.0,copy_paste=0.0)
    record=dict(status="running",started_at=timestamp(),dataset_inventory=dataset_stats,parameters=params,
                python=sys.version.split()[0],torch=torch.__version__,
                cuda=torch.version.cuda,ultralytics=ultralytics.__version__,
                platform=platform.platform())
    log_file.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
    start=time.perf_counter()
    model=None
    try:
        model=YOLO(args.model)
        train_kwargs=dict(
                    data=str(data),epochs=args.epochs,batch=args.batch,
                    imgsz=args.imgsz,device=args.device,workers=args.workers,
                    project=str(run_project),name=run_name,exist_ok=False,
                    fliplr=0.0,flipud=0.0,degrees=0.0,
                    shear=0.0,perspective=0.0,scale=0.0,translate=0.0,
                    hsv_h=0.0,hsv_s=0.0,hsv_v=0.0,mosaic=0.0,
                    mixup=0.0,copy_paste=0.0)
        if args.input_filter != "none":
            RuntimePreprocessTrainer.MODE = args.input_filter
            RuntimePreprocessValidator.MODE = args.input_filter
            train_kwargs["trainer"] = RuntimePreprocessTrainer
            print(f"Runtime input filter: 3x3 mean smoothing; color={args.input_filter}")
        model.train(**train_kwargs)
        record["status"]="completed"
        metrics=getattr(model,"metrics",None)
        if metrics is not None and getattr(metrics,"results_dict",None) is not None:
            record["metrics"]={k:float(v) for k,v in metrics.results_dict.items()}
    except BaseException as exc:
        record["status"]="interrupted" if isinstance(exc,KeyboardInterrupt) else "failed"
        record["error"]=f"{type(exc).__name__}: {exc}"
        raise
    finally:
        record["finished_at"]=timestamp()
        record["elapsed_seconds"]=round(time.perf_counter()-start,2)
        total=int(round(record["elapsed_seconds"]))
        hours,rem=divmod(total,3600)
        minutes,seconds=divmod(rem,60)
        record["elapsed_hms"]=f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        trainer=getattr(model,"trainer",None) if model is not None else None
        if trainer is not None and getattr(trainer,"save_dir",None) is not None:
            run_dir=Path(trainer.save_dir)
            record["run_dir"]=str(run_dir)
            csv_path=run_dir/"results.csv"
            if csv_path.is_file():
                try:
                    with csv_path.open(encoding="utf-8-sig",newline="") as f:
                        rows=list(csv.DictReader(f))
                    if rows:
                        record["last_epoch_metrics"]={k.strip():v for k,v in rows[-1].items()}
                        record["recorded_epochs"]=len(rows)
                except (OSError,ValueError) as exc:
                    record["results_csv_warning"]=str(exc)
        log_file.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
        # Summary is appended only to the shared CSV; avoid duplicated per-run CSVs.
        metrics=record.get("metrics",{})
        last=record.get("last_epoch_metrics",{})
        train_stats=dataset_stats["splits"].get("train",{})
        val_stats=dataset_stats["splits"].get("val",{})
        train_groups=train_stats.get("by_group",{})
        train_sources=train_stats.get("by_group_source",{})
        val_groups=val_stats.get("by_group",{})
        test_stats=dataset_stats["splits"].get("test",{})
        summary={
            "experiment":run_name,
            "log_file":str(log_file),
            "status":record["status"],
            "started_at":record["started_at"],
            "finished_at":record["finished_at"],
            "elapsed_hms":record["elapsed_hms"],
            "elapsed_seconds":record["elapsed_seconds"],
            "epochs_requested":args.epochs,
            "epochs_recorded":record.get("recorded_epochs",""),
            "batch":args.batch,
            "imgsz":args.imgsz,
            "input_filter":args.input_filter,
            "dataset":str(data),
            "train_images":train_stats.get("images",0),
            "train_original_images":train_stats.get("original_images",0),
            "train_augmented_images":train_stats.get("augmented_images",0),
            "train_instances":train_stats.get("instances",0),
            "train_h01_images":train_groups.get("h01",0),
            "train_h01_original":train_sources.get("h01",{}).get("original",0),
            "train_h01_augmented":train_sources.get("h01",{}).get("augmented",0),
            "train_h02_images":train_groups.get("h02",0),
            "train_h02_original":train_sources.get("h02",{}).get("original",0),
            "train_h02_augmented":train_sources.get("h02",{}).get("augmented",0),
            "train_h03_images":train_groups.get("h03",0),
            "train_h03_original":train_sources.get("h03",{}).get("original",0),
            "train_h03_augmented":train_sources.get("h03",{}).get("augmented",0),
            "val_images":val_stats.get("images",0),
            "val_original_images":val_stats.get("original_images",0),
            "val_augmented_images":val_stats.get("augmented_images",0),
            "val_instances":val_stats.get("instances",0),
            "val_single_images":val_groups.get("single_cards",0),
            "val_two_cards_images":val_groups.get("two_cards",0),
            "val_three_cards_images":val_groups.get("three_cards",0),
            "test_configured":"test" in dataset_stats["splits"],
            "test_images":test_stats.get("images",""),
            "test_original_images":test_stats.get("original_images",""),
            "test_augmented_images":test_stats.get("augmented_images",""),
            "test_instances":test_stats.get("instances",""),
            "run_dir":record.get("run_dir",""),
        }
        for output_key,metric_key in (
            ("precision","metrics/precision(B)"),
            ("recall","metrics/recall(B)"),
            ("mAP50","metrics/mAP50(B)"),
            ("mAP50_95","metrics/mAP50-95(B)"),
        ):
            summary[output_key]=metrics.get(metric_key,last.get(metric_key,""))
        # A single UTF-8 BOM CSV table for all experiments, with one row per run.
        index_path=log_dir/"training_history.csv"
        prior=[]
        if index_path.is_file():
            with index_path.open("r",encoding="utf-8-sig",newline="") as f:
                prior=list(csv.DictReader(f))
        prior=[r for r in prior if r.get("log_file")!=str(log_file)]
        fields=list(dict.fromkeys(list(summary)+[k for r in prior for k in r]))
        prior.append(summary)
        with index_path.open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            writer.writerows(prior)
        print(f"Experiment history: {index_path}")
        print(f"Experiment log: {log_file}")

        print("Started: "+record["started_at"])
        print("Finished: "+record["finished_at"])
        print("Elapsed: "+record["elapsed_hms"]+" ("+str(record["elapsed_seconds"])+" seconds)")
        if record.get("run_dir"):
            print(f"Ultralytics run: {record['run_dir']}")


if __name__=="__main__":
    main()

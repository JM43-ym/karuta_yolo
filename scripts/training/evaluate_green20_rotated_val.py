"""Re-evaluate existing RGB and gray models on a rotated multi-card Val60 dataset.

Requires that rotated Val was built first. Applies the SAME input-time 3x3
mean filter as training, without retraining or overwriting previous results.
"""
from __future__ import annotations
import sys
from pathlib import Path
SCRIPTS=Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:sys.path.insert(0,str(SCRIPTS))

import argparse
from ultralytics import YOLO
from training.train_green20 import RuntimePreprocessValidator


def main():
    root=Path(__file__).resolve().parents[2]
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,
        default=root/"data/datasets/green20_val_multi_rot90_270/data.yaml")
    ap.add_argument("--model",type=Path,required=True)
    ap.add_argument("--input-filter",choices=("rgb","gray"),required=True)
    ap.add_argument("--imgsz",type=int,default=640)
    ap.add_argument("--batch",type=int,default=32)
    ap.add_argument("--device",default="0")
    ap.add_argument("--name",required=True)
    args=ap.parse_args()
    data=args.data.resolve()
    if not data.is_file():ap.error(f"Val YAML missing: {data}")
    if not args.model.is_file():ap.error(f"Model missing: {args.model}")
    target=root/"runs/green20_val_comparison"/args.name
    if target.exists():ap.error(f"Result folder already exists: {target}")
    RuntimePreprocessValidator.MODE=args.input_filter
    model=YOLO(str(args.model))
    metrics=model.val(
        validator=RuntimePreprocessValidator,
        data=str(data),imgsz=args.imgsz,batch=args.batch,device=args.device,
        project=str(target.parent),name=args.name,exist_ok=False,
        plots=True,conf=0.001
    )
    print("Rotated-Val results:")
    print("Precision",round(float(metrics.box.mp),5))
    print("Recall",round(float(metrics.box.mr),5))
    print("mAP50",round(float(metrics.box.map50),5))
    print("mAP50-95",round(float(metrics.box.map),5))
    print("Saved:",target)


if __name__=="__main__":
    main()

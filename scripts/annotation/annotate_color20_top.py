"""Auto-annotate a color20 top-image session; global 100-class IDs.

Use after scripts/renaming/rename_color20_top.py.
For YOLO 100-class dataset, class_id = card_id - 1, NOT 0..19.
Reuses original white-face + expanded-border detection from green20;
review ALL previews especially with different backgrounds.

Example:
 uv run --no-sync python scripts/annotation/annotate_color20_top.py --color blue --bright-threshold 135
"""
from __future__ import annotations
import argparse
import csv
import re
import sys
from pathlib import Path

SCRIPTS=Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:sys.path.insert(0,str(SCRIPTS))
from annotation.auto_annotate import read_image, save_image, candidate_rects, make_annotation
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--color",required=True)
    ap.add_argument("--height",choices=("h01","h02","h03"),default="h01")
    ap.add_argument("--session",default="s01")
    ap.add_argument("--split",choices=("train","val","test"),default="train")
    ap.add_argument("--input",type=Path,default=None)
    ap.add_argument("--output",type=Path,default=None)
    ap.add_argument("--border-width",type=float,default=0.10)
    ap.add_argument("--border-height",type=float,default=0.06)
    ap.add_argument("--bright-threshold",type=int,default=135)
    args=ap.parse_args()
    if not re.fullmatch(r"[a-z]+",args.color) or not re.fullmatch(r"s\d\d",args.session):
        ap.error("Invalid --color or --session")
    if not 0<=args.border_width<=0.30 or not 0<=args.border_height<=0.30:
        ap.error("Border expansion should be in 0..0.30")
    if not 0<=args.bright_threshold<=255:ap.error("Invalid brightness threshold")
    metadata=ROOT/f"data/metadata/{args.color}20_cards.csv"
    if not metadata.is_file():ap.error(f"Missing metadata: {metadata}")
    with metadata.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    cards={int(r["card_id"]):r for r in rows}
    if len(cards)!=20:ap.error("Expected 20 unique card IDs")
    directory=(args.input if args.input else ROOT/f"data/raw/{args.color}20"/args.split/"single/top"/f"{args.height}_{args.session}").resolve()
    output=(args.output if args.output else ROOT/f"data/annotations/{args.color}20"/f"{args.color}20_{args.height}_{args.session}").resolve()
    if not directory.is_dir():ap.error(f"Image folder not found: {directory}")
    if output==directory or directory in output.parents:ap.error("Annotations cannot go in raw photo directory")
    paths=sorted(p for p in directory.iterdir() if p.suffix.lower() in (".png",".jpg",".jpeg"))
    if len(paths)!=20:ap.error(f"Expected 20 images, found {len(paths)}")
    target_labels=output/"labels";previews=output/"previews"
    # Do not overwrite manual corrections and reviewed reports.
    if output.exists():ap.error(f"Output already exists; no overwrite: {output}")
    target_labels.mkdir(parents=True)
    previews.mkdir(parents=True)
    report=[]
    for p in paths:
        item={"filename":p.name,"card_id":"","class_id":"","status":"","method":"",
              "score":"","image_width":"","image_height":"","corner_points_px":""}
        try:
            match=re.fullmatch(rf"card_(\d{{3}})_top_{args.height}_{args.session}\.(png|jpg|jpeg)",p.name,re.I)
            if not match:raise ValueError("Expected card_NNN_top_h01_s01.png filename")
            card_id=int(match.group(1))
            if card_id not in cards:raise ValueError(f"Card {card_id} missing in metadata")
            img=read_image(p)
            h,w=img.shape[:2]
            candidates=candidate_rects(img,args.border_width,args.border_height,args.bright_threshold)
            if not candidates:raise ValueError("No suitable bright-card rectangle")
            score,corners,method=candidates[0]
            bbox=make_annotation(img,corners)
            if bbox is None:raise ValueError("Invalid bbox")
            class_id=card_id-1
            (target_labels/f"{p.stem}.txt").write_text(
                str(class_id)+" "+" ".join(f"{v:.6f}" for v in bbox)+"\n",encoding="utf-8")
            item.update(card_id=card_id,class_id=class_id,status="REVIEW",
                method=method,score=round(score,4),image_width=w,image_height=h,
                corner_points_px=";".join(f"{x:.1f},{y:.1f}" for x,y in corners))
            vis=img.copy()
            cv2.polylines(vis,[corners.astype(np.int32)],True,(0,165,255),3)
            cx,cy,bw,bh=bbox
            x0=int((cx-bw/2)*w);x1=int((cx+bw/2)*w)
            y0=int((cy-bh/2)*h);y1=int((cy+bh/2)*h)
            cv2.rectangle(vis,(x0,y0),(x1,y1),(255,200,0),2)
            cv2.putText(vis,f"Card {card_id:03d} | class {class_id} | REVIEW",
                (20,40),cv2.FONT_HERSHEY_SIMPLEX,.9,(0,255,255),2)
            scale=min(1.0,1100/max(h,w))
            if scale<1:vis=cv2.resize(vis,(round(w*scale),round(h*scale)))
            save_image(previews/(p.stem+".jpg"),vis)
        except (ValueError,OSError,cv2.error) as ex:
            item["status"]=f"FAIL: {ex}"
        report.append(item)
        print(f"{p.name}: {item['status']} {item['class_id']}")
    with (output/"report.csv").open("w",encoding="utf-8-sig",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(report[0]))
        wr.writeheader();wr.writerows(report)
    print(f"Report: {output/'report.csv'}")
    print(f"Previews: {previews}")
    print("REVIEW means machine-generated, NOT human-verified. Check 20 previews.")
    print(f"Detected: {sum(r['status']=='REVIEW' for r in report)}/20")


if __name__=="__main__":
    main()

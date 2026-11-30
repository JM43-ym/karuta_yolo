"""Rename 20 top-view card images using data/metadata/{color}20_cards.csv.

For blue20: karuta_1.png -> card_003_top_h01_s01.png, ...
Filename sequence MUST match CSV group_id order; inspect dry-run before --apply.

Example:
 uv run --no-sync python scripts/renaming/rename_color20_top.py --color blue
 uv run --no-sync python scripts/renaming/rename_color20_top.py --color blue --apply
"""
from __future__ import annotations
import argparse
import csv
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
EXTS={".png",".jpg",".jpeg"}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--color",required=True,help="E.g. blue for blue20")
    ap.add_argument("--height",choices=("h01","h02","h03"),default="h01")
    ap.add_argument("--session",default="s01")
    ap.add_argument("--split",choices=("train","val","test"),default="train")
    ap.add_argument("--folder",type=Path,default=None)
    ap.add_argument("--apply",action="store_true")
    args=ap.parse_args()
    if not re.fullmatch(r"[a-z]+",args.color) or not re.fullmatch(r"s\d\d",args.session):
        ap.error("Color must be a lowercase word and session must look like s01")
    folder=(args.folder if args.folder else ROOT/f"data/raw/{args.color}20"/args.split/"single/top"/f"{args.height}_{args.session}").resolve()
    metadata=ROOT/f"data/metadata/{args.color}20_cards.csv"
    if not folder.is_dir():ap.error(f"Photo folder not found: {folder}")
    if not metadata.is_file():ap.error(f"Metadata CSV not found: {metadata}")
    with metadata.open(encoding="utf-8-sig",newline="") as f:
        records=sorted(csv.DictReader(f),key=lambda r:r["group_id"])
    if len(records)!=20 or len({r["card_id"] for r in records})!=20:
        ap.error("Metadata needs 20 distinct card IDs")
    photos=[p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTS]
    by_number={}
    for p in photos:
        match=re.fullmatch(r"karuta_(\d+)\.(png|jpg|jpeg)",p.name,re.I)
        if not match:
            ap.error(f"Unexpected input photo: {p.name}. Expect karuta_1.png to karuta_20.png")
        number=int(match.group(1))
        if number in by_number:ap.error(f"Duplicate source number {number}")
        by_number[number]=p
    if set(by_number)!=set(range(1,21)):
        ap.error(f"Expected karuta_1 to karuta_20; found {sorted(by_number)}")
    plan=[]
    for i,record in enumerate(records,1):
        source=by_number[i]
        card_id=int(record["card_id"])
        dest=folder/f"card_{card_id:03d}_top_{args.height}_{args.session}{source.suffix.lower()}"
        if dest.exists():ap.error(f"Destination already exists: {dest}")
        plan.append((source,dest,record))
    print(f"Metadata: {metadata}")
    print(f"Folder:   {folder}")
    print("Verify that photo order matches A01-A20 / CSV group order!")
    for source,dest,record in plan:
        print(f"{record['group_id']}: {source.name} -> {dest.name} ({record['decision_prefix']})")
    if not args.apply:
        print("PREVIEW ONLY. Nothing changed. Add --apply after review.")
        return
    for source,dest,_ in plan:
        source.rename(dest)
    print("READY: All 20 photos renamed. Originals were renamed in place (not copied).")


if __name__=="__main__":
    main()

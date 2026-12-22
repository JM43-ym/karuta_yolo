"""Create readable annotated Top-3 images from diagnostic CSV and original photos.

Example:
 uv run --no-sync python scripts/inference/visualize_karuta100_top3.py --source data/raw/karuta100/test/multi/spaced --results runs/karuta100_labeled/trial_stage6_test5_top3_conf10_fixed/top3
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from PIL import Image, ImageDraw
from predict_green20 import select_font

ROOT = Path(__file__).resolve().parents[2]


def get_path(path):
    p = Path(path)
    return (p if p.is_absolute() else ROOT / p).resolve()


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, help="Directory of original images")
    ap.add_argument("--results", required=True, help="Top3 result directory containing top3_detected.csv")
    args = ap.parse_args()
    source, results = get_path(args.source), get_path(args.results)
    csvfile = results / "top3_detected.csv"
    if not csvfile.is_file():
        raise FileNotFoundError(csvfile)
    by_image = defaultdict(list)
    with csvfile.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            by_image[row["image"]].append(row)
    outdir = results / "visualizations"
    outdir.mkdir(parents=True, exist_ok=True)
    font = select_font(23)
    small = select_font(20)
    if font is None or small is None:
        raise RuntimeError("Japanese font unavailable; install Yu Gothic or Noto Sans CJK")
    for name, rows in sorted(by_image.items()):
        imgpath = source / name
        if not imgpath.exists():
            raise FileNotFoundError(f"Original image missing: {imgpath}")
        original = Image.open(imgpath).convert("RGB")
        panel = 950
        height = max(original.height, 110 + 76 * len(rows))
        canvas = Image.new("RGB", (original.width + panel, height), "white")
        canvas.paste(original)
        draw = ImageDraw.Draw(canvas)
        text_x = original.width + 20
        draw.text((text_x, 15), f"{name} / {len(rows)} detected", fill="#15345c", font=font)
        draw.text((text_x, 53), "札番号（決まり字） | Top-1 / Top-2 / Top-3 と信頼度", fill="#244969", font=small)
        for i, row in enumerate(rows, 1):
            x0, y0, x1, y1 = (float(row[k]) for k in ("x0","y0","x1","y1"))
            draw.rectangle([x0,y0,x1,y1], outline="#1976d2", width=3)
            bx,by=x0,max(0,y0-28)
            draw.rectangle([bx,by,bx+40,by+28], fill="#153f88")
            draw.text((bx+4,by),str(i),fill="white",font=small)
            prefix = row.get("top1_prefix", "")
            draw.text((text_x, 88 + 76 * (i-1)),
                      f"{i:02d}. 予測: {row['predicted_card_id']}（{prefix}）",
                      fill="#142b44", font=small)
            parts = []
            for j in (1, 2, 3):
                cid = row[f"top{j}_card_id"]
                pfx = row.get(f"top{j}_prefix", "")
                value = float(row[f"top{j}_confidence"])
                parts.append(f"{j}位 {cid}（{pfx}） {value*100:.2f}%")
            draw.text((text_x + 28, 119 + 76 * (i-1)),
                      "  /  ".join(parts), fill="#244969", font=small)
        out = outdir / (Path(name).stem + "_top3.png")
        canvas.save(out)
        print(f"Saved: {out}")
    print(f"READY: {len(by_image)} images, folder: {outdir}")


if __name__ == "__main__":
    run()

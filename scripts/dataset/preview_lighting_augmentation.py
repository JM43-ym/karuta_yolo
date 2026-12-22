"""Preview illumination augmentation strengths WITHOUT training or touching source images.

Run at repository root, e.g.
  uv run --no-sync python scripts/dataset/preview_lighting_augmentation.py \
      --source data/datasets/karuta100_top_rot90_270_pm10_h03_stage1/images/train \
      --limit 1

The numbers represent simulated pixel-domain intensity changes, NOT lux.
Outputs contact sheets, individual PNG variants, and metadata CSV.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
# Factor 1.00 is unchanged. Values are relative brightness, NOT measured lux.
BRIGHTNESS = (0.65, 0.80, 0.90, 1.00, 1.10, 1.25, 1.40, 1.60)
CONTRAST = (0.75, 0.90, 1.10, 1.25)
STRENGTHS = (0.15, 0.30, 0.45)


def read_image(path: Path) -> np.ndarray:
    # cv2.imdecode handles Windows paths with Japanese characters.
    a = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if a is None:
        raise ValueError(f"Cannot decode: {path}")
    return cv2.cvtColor(a, cv2.COLOR_BGR2RGB)


def save_image(path: Path, rgb: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError(f"Encoding failed: {path}")
    data.tofile(str(path))


def brightness(rgb: np.ndarray, factor: float) -> np.ndarray:
    # Change channel intensities while preserving resolution and coordinates.
    return np.clip(rgb.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def contrast(rgb: np.ndarray, factor: float) -> np.ndarray:
    # Neutral gray centered contrast, no geometry change.
    return np.clip((rgb.astype(np.float32) - 127.5) * factor + 127.5, 0, 255).astype(np.uint8)


def gradient(rgb: np.ndarray, kind: str, amount: float) -> np.ndarray:
    h, w = rgb.shape[:2]
    x = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    y = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    if kind == "right_dark":
        field = 1 - amount * (x + 1) / 2
    elif kind == "right_bright":
        field = 1 + amount * (x + 1) / 2
    elif kind == "left_dark":
        field = 1 - amount * (1 - x) / 2
    elif kind == "center_bright":
        radius = (x / 0.8) ** 2 + (y / 0.8) ** 2
        field = 1 + amount * np.exp(-2 * radius)
    elif kind == "edge_dark":
        radius = np.clip((x*x + y*y) / 2, 0, 1)
        field = 1 - amount * radius
    else:
        raise ValueError(kind)
    return np.clip(rgb.astype(np.float32) * field[:, :, None], 0, 255).astype(np.uint8)


def font(size: int):
    for path in (
        "C:/Windows/Fonts/meiryo.ttc",
        "C:/Windows/Fonts/YuGothM.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def contact_sheet(variants: list[tuple[str, np.ndarray]], target: Path, width=400, height=295, cols=4):
    rows = (len(variants) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * width, rows * height), "white")
    dr = ImageDraw.Draw(sheet)
    label_font = font(18)
    for i, (label, rgb) in enumerate(variants):
        im = Image.fromarray(rgb)
        im.thumbnail((width - 20, height - 48))
        xx = (i % cols) * width
        yy = (i // cols) * height
        sheet.paste(im, (xx + (width - im.width)//2, yy + 6))
        dr.text((xx+10, yy+height-35), label, fill="#173963", font=label_font)
    target.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=Path("data/datasets/karuta100_top_rot90_270_pm10_h03_stage1/images/train"),
                        help="One training image or directory of training images. Do not use Test.")
    parser.add_argument("--limit", type=int, default=1,
                        help="Maximum images to preview from a directory")
    parser.add_argument("--output", type=Path, default=Path("runs/lighting_augmentation_preview"))
    a = parser.parse_args()
    source = a.source if a.source.is_absolute() else ROOT / a.source
    out = a.output if a.output.is_absolute() else ROOT / a.output
    if a.limit < 1:
        parser.error("--limit must be >= 1")
    if not source.exists():
        parser.error(f"Source not found: {source}")
    if source.is_file():
        paths = [source]
    else:
        paths = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in EXTS)[:a.limit]
    if not paths:
        parser.error(f"No images found in {source}")
    if out.exists() and any(out.iterdir()):
        parser.error(f"Output already contains files; choose a fresh --output: {out}")
    out.mkdir(parents=True, exist_ok=True)
    metadata = []
    for image_i, path in enumerate(paths, 1):
        rgb = read_image(path)
        name = f"{image_i:02d}_{path.stem}"
        variants = {"original": rgb}
        groups = {"brightness": [("original (1.00x)", rgb)],
                  "contrast": [("original (1.00x)", rgb)],
                  "gradient": [("original", rgb)]}
        for factor in BRIGHTNESS:
            if factor == 1.0:
                continue
            key = f"brightness_{factor:.2f}x"
            variants[key] = brightness(rgb, factor)
            groups["brightness"].append((key, variants[key]))
        for factor in CONTRAST:
            key = f"contrast_{factor:.2f}x"
            variants[key] = contrast(rgb, factor)
            groups["contrast"].append((key, variants[key]))
        for kind in ("right_dark", "right_bright", "left_dark", "center_bright", "edge_dark"):
            for amount in STRENGTHS:
                key = f"{kind}_{amount:.2f}"
                variants[key] = gradient(rgb, kind, amount)
                groups["gradient"].append((key, variants[key]))
        sample_dir = out / name
        for key, arr in variants.items():
            file = sample_dir / "images" / (key + ".png")
            save_image(file, arr)
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            saturated = float(np.mean((arr == 255).any(axis=2)) * 100)
            metadata.append(dict(source=str(path), variant=key, output=str(file),
                                 mean_gray=round(float(gray.mean()),2),
                                 p05_gray=round(float(np.percentile(gray,5)),2),
                                 p95_gray=round(float(np.percentile(gray,95)),2),
                                 pct_any_channel_saturated=round(saturated,2)))
        for kind, values in groups.items():
            sheet = sample_dir / f"comparison_{kind}.png"
            contact_sheet(values, sheet)
            print(f"Created: {sheet}")
        print(f"Source: {path.name} -> {len(variants)} variants (same resolution, no labels changed)")
    with (out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metadata[0]))
        writer.writeheader()
        writer.writerows(metadata)
    print(f"READY: {len(paths)} source image(s). Output: {out}")
    print("IMPORTANT: pixel multipliers are illustrative, NOT lux-equivalent; no Test images were read.")


if __name__ == "__main__":
    main()

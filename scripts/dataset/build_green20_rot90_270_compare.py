"""Build 42-direction top-card rotations while reusing old video, synthetic and Val images.

No original images are modified. No image copies of the 4200 video frames,
800 synthetic multi-card frames, or 60 independent validation images.

Usage (from project root):
  uv run --no-sync python scripts/dataset/build_green20_rot90_270_compare.py
  uv run --no-sync python scripts/dataset/build_green20_rot90_270_compare.py --build
"""
from __future__ import annotations
import argparse
from pathlib import Path
import yaml

from build_green20_near_front_multi_val import (
    ROOT, map_green, top_sources, scale_by_area,
    load_image, augment_scaled, save_png, write_label
)

DEFAULT_BASE = ROOT / "data/datasets/green20_near_front_multi_val"
DEFAULT_MULTI = ROOT / "data/datasets/green20_near_front_synthetic_multi_h03"
DEFAULT_OUTPUT = ROOT / "data/datasets/green20_rot90_270_pm10_step1_multi_h03"
ROTATIONS = [((center + offset) % 360) for center in (90, 270) for offset in range(-10, 11)]


def find_synthetic_dir(multi_data: Path) -> Path:
    with multi_data.open(encoding="utf-8-sig") as f:
        config = yaml.safe_load(f)
    paths = config.get("train")
    if isinstance(paths, str):
        paths = [paths]
    for path in paths or []:
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = Path(config.get("path", multi_data.parent)) / candidate
        if candidate.resolve().is_dir() and len(list(candidate.glob("synth_*cards_*.png"))) == 800:
            return candidate.resolve()
    raise ValueError(f"Cannot identify 800 synthetic Train files in {multi_data}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE, help="Existing Train8520/Val60 dataset folder")
    ap.add_argument("--multi", type=Path, default=DEFAULT_MULTI, help="Existing h03 synthetic-multi dataset folder")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--build", action="store_true")
    args = ap.parse_args()
    base = args.base.resolve()
    multi = args.multi.resolve()
    out = args.output.resolve()
    video_image_dir = base / "images/train"
    video_label_dir = base / "labels/train"
    val_image_dir = base / "images/val"
    val_label_dir = base / "labels/val"
    if not all(p.is_dir() for p in (video_image_dir, video_label_dir, val_image_dir, val_label_dir)):
        ap.error("Expected original Train8520/Val60 base dataset not found")
    val_images = sorted(val_image_dir.glob("*.png"))
    video = sorted(p for p in video_image_dir.glob("*.png")
                   if "_LR_" in p.name or "_FB_" in p.name)
    if len(video) != 4200 or len(val_images) != 60:
        ap.error(f"Unexpected original counts: video={len(video)} Val={len(val_images)}")
    synthetic = sorted(find_synthetic_dir(multi/"data.yaml").glob("synth_*cards_*.png"))
    if len(synthetic) != 800:
        ap.error(f"Expected 800 synthetic images, found {len(synthetic)}")
    for p in video:
        if not (video_label_dir / (p.stem+".txt")).is_file():
            ap.error(f"Missing video label: {p.name}")
    synthetic_labels = synthetic[0].parents[2] / "labels/train"
    for p in synthetic:
        if not (synthetic_labels / (p.stem+".txt")).is_file():
            ap.error(f"Missing synthetic label: {p.name}")
    for p in val_images:
        if not (val_label_dir / (p.stem+".txt")).is_file():
            ap.error(f"Missing Val label: {p.name}")
    mapping, names = map_green()
    tops = {h: top_sources(h,"s01",mapping) for h in ("h01","h02","h03")}
    sizes = {h:scale_by_area(items) for h,items in tops.items()}
    scales = [1.,sizes["h02"]/sizes["h01"],sizes["h03"]/sizes["h01"]]
    n_top = len(tops["h01"]) * len(scales) * len(ROTATIONS)
    total = len(video) + len(synthetic) + n_top
    print(f"Top rotations: {ROTATIONS}")
    print(f"Top={n_top}; video={len(video)}; synthetic={len(synthetic)}; Train={total}; Val={len(val_images)}")
    if total != 7520:
        ap.error(f"Unexpected total {total}, expected 7520")
    print(f"Target dataset: {out}")
    if not args.build:
        print("CHECK ONLY: add --build to create the new top-card images and manifests.")
        return
    if out.exists():
        ap.error(f"Output already exists; never overwrite: {out}")
    if ROOT not in out.parents or (ROOT/"data/raw") in out.parents:
        ap.error("Output must be under this project's data/datasets area")
    train_dir = out/"images/train"
    label_dir = out/"labels/train"
    train_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    created = []
    try:
        for source, cls, pts in tops["h01"]:
            img = load_image(source)
            for si, scale in enumerate(scales):
                for angle in ROTATIONS:
                    aug, xywh = augment_scaled(img,pts,scale,angle)
                    stem = f"{source.stem}_scale{si}_rot{angle:03d}"
                    target = train_dir/(stem+".png")
                    save_png(target,aug)
                    write_label(label_dir/(stem+".txt"),cls,xywh)
                    created.append(target)
        all_train = [*video,*synthetic,*created]
        assert len(all_train)==7520
        (out/"train.txt").write_text("\n".join(p.resolve().as_posix() for p in all_train)+"\n", encoding="utf-8")
        config = {
            "path": out.as_posix(),
            "train": "train.txt",
            "val": val_image_dir.as_posix(),
            "nc": 20,
            "names": {i:n for i,n in enumerate(names)}
        }
        (out/"data.yaml").write_text(yaml.safe_dump(config,allow_unicode=True,sort_keys=False),encoding="utf-8")
        (out/"experiment_info.txt").write_text(
            "Train video=4200, top=2520 (20 cards*3 scales*42 rotations), synthetic=800.\n"
            "Val 60 unchanged. 90 and 270 degrees +/-10 in 1 degree steps.\n"
            "Input 3x3 smoothing and color/grayscale are applied at runtime, not saved here.\n"
            f"Base={base}\nMulti={multi}\n", encoding="utf-8")
    except Exception:
        print(f"Incomplete output retained for inspection: {out}")
        raise
    print(f"READY: {total} Train and 60 Val: {out/'data.yaml'}")


if __name__ == "__main__":
    main()

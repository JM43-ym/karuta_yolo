"""YOLO11n 100-class Top-3 diagnostic (non-destructive to existing inference).

Collect pre-NMS decoded head candidates via a forward hook.
Output:
  top3_detected.csv: top-3 class scores associated with final kept detections.
  raw_candidates.csv: pre-NMS top candidates including those absent from final output.
This is a diagnostic: raw candidates are NOT identical to final detections.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.utils import ops

from predict_karuta100 import read_mapping, ROOT
from inference.predict_green20 import RuntimePreprocessPredictor
from inference.prediction_filter import select_indices


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("runs/karuta100/trial_stage6_rgb_b32_960/weights/best.pt"))
    p.add_argument("--source", type=Path, default=Path("data/raw/karuta100/test/multi/spaced"))
    p.add_argument("--name", default="trial_stage6_test5_top3")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--conf", type=float, default=0.10)
    p.add_argument("--input-filter", choices=["none", "rgb", "gray"], default="rgb")
    p.add_argument("--max-cards", type=int, default=20)
    p.add_argument("--raw-min-conf", type=float, default=0.01)
    p.add_argument("--raw-limit", type=int, default=300, help="Maximum raw proposals per image, sorted by top-1 score.")
    p.add_argument("--device", default="0")
    return p.parse_args()


def resolve(p):
    p = Path(p)
    return (p if p.is_absolute() else ROOT / p).resolve()


def rows_for_top3(scores, mapping):
    values, ids = torch.topk(scores, 3)
    result = {}
    for rank, (v, idx) in enumerate(zip(values.tolist(), ids.tolist()), 1):
        cid = int(idx) + 1
        result[f"top{rank}_card_id"] = f"{cid:03d}"
        result[f"top{rank}_prefix"] = mapping[cid][1]
        result[f"top{rank}_confidence"] = round(float(v), 6)
    return result


def xyxy_iou_many(boxes, one):
    lt = torch.maximum(boxes[:, :2], one[:2])
    rb = torch.minimum(boxes[:, 2:], one[2:])
    wh = (rb - lt).clamp(min=0)
    intersection = wh[:, 0] * wh[:, 1]
    area_a = ((boxes[:, 2:] - boxes[:, :2]).clamp(min=0)).prod(1)
    area_b = ((one[2:] - one[:2]).clamp(min=0)).prod()
    return intersection / (area_a + area_b - intersection).clamp(min=1e-8)


def main():
    a = args_parser()
    model_path, source = resolve(a.model), resolve(a.source)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not source.is_dir():
        raise NotADirectoryError(f"Input folder not found: {source}")
    if not 0 < a.raw_min_conf < a.conf < 1:
        raise ValueError("Expected 0 < raw-min-conf < conf < 1")
    if a.raw_limit <= 0 or a.max_cards <= 0:
        raise ValueError("Limits must be positive")
    outdir = ROOT / "runs/karuta100_labeled" / a.name / "top3"
    if outdir.exists():
        raise FileExistsError(f"Output exists; choose a new --name: {outdir}")

    mapping = read_mapping()
    model = YOLO(str(model_path))
    if len(model.names) != 100:
        raise RuntimeError(f"Expected 100 classes, got {len(model.names)}")
    # Capture decoded output of detection head BEFORE Ultralytics NMS.
    # For standard YOLO11 Detect eval mode: (decoded [B,4+nc,N], raw feature maps).
    capture = {}
    def head_hook(module, inputs, output):
        x = output[0] if isinstance(output, (tuple, list)) else output
        if not isinstance(x, torch.Tensor) or x.ndim != 3:
            raise RuntimeError(f"Unexpected YOLO Detect head output type/shape: {type(x)}")
        if x.shape[1] != 104:
            raise RuntimeError(f"Expected [B,104,N], got {tuple(x.shape)}")
        capture["decoded"] = x.detach()
        f0_h, f0_w = inputs[0][0].shape[-2:]
        stride0 = float(module.stride[0].item())
        capture["input_hw"] = (round(f0_h * stride0), round(f0_w * stride0))

    handle = model.model.model[-1].register_forward_hook(head_hook)
    if a.input_filter != "none":
        RuntimePreprocessPredictor.MODE = a.input_filter
    kwargs = dict(source=str(source), imgsz=a.imgsz, conf=a.conf,
                  device=a.device, verbose=False, stream=True, batch=1)
    if a.input_filter != "none":
        kwargs["predictor"] = RuntimePreprocessPredictor
    detected_rows, raw_rows = [], []
    images = 0
    try:
        for res in model.predict(**kwargs):
            images += 1
            name = Path(res.path).name
            decoded = capture.get("decoded")
            input_hw = capture.get("input_hw")
            if decoded is None or input_hw is None or decoded.shape[0] != 1:
                raise RuntimeError("Could not capture a single-image decoded tensor and input geometry")
            pred = decoded[0].float().cpu()
            probs = pred[4:104].T.contiguous()   # [N,100]
            boxes = ops.xywh2xyxy(pred[:4].T.contiguous())
            boxes = ops.scale_boxes(input_hw, boxes, res.orig_shape).cpu()
            best_scores, _ = probs.max(1)

            # Apply the same final 20-card selection used by predict_karuta100.py.
            bxs = list(res.boxes) if res.boxes is not None else []
            final_boxes = [tuple(float(v) for v in b.xyxy[0].tolist()) for b in bxs]
            final_scores = [float(b.conf.item()) for b in bxs]
            kept = select_indices(final_boxes, final_scores, max_cards=a.max_cards,
                                  iou_threshold=0.55, coverage_threshold=0.80)
            kept_boxes = [res.boxes[k].xyxy[0].float().cpu() for k in kept]
            for idx in kept:
                b = bxs[idx]
                one = b.xyxy[0].float().cpu()
                ious = xyxy_iou_many(boxes, one)
                cls = int(b.cls.item())
                matches = (probs.argmax(1) == cls) & (ious >= 0.50)
                if not bool(matches.any()):
                    # The diagnostic cannot safely assign a raw class vector here.
                    raise RuntimeError(f"Cannot match final detection to raw proposal: {name}, card={cls+1}, best_iou={float(ious.max()):.3f}")
                candidates = torch.where(matches)[0]
                matched = candidates[ious[candidates].argmax()].item()
                coords = [round(float(v), 1) for v in one.tolist()]
                detected_rows.append(dict(image=name, predicted_card_id=f"{cls+1:03d}",
                    final_confidence=round(float(b.conf.item()), 6),
                    x0=coords[0], y0=coords[1], x1=coords[2], y1=coords[3],
                    raw_match_iou=round(float(ious[matched]), 5),
                    **rows_for_top3(probs[matched], mapping)))

            # Save raw candidates including low-confidence or filtered proposals.
            # Only top raw-limit by top-1 score; duplicates are intentionally retained.
            valid = torch.where(best_scores >= a.raw_min_conf)[0]
            order = valid[best_scores[valid].argsort(descending=True)[:a.raw_limit]]
            for raw_rank, index in enumerate(order.tolist(), 1):
                box = boxes[index]
                overlapping_final = any(float(xyxy_iou_many(box[None], fb)[0]) >= 0.5
                                        for fb in kept_boxes)
                coords = [round(float(v), 1) for v in box.tolist()]
                raw_rows.append(dict(image=name, raw_rank=raw_rank,
                    raw_top1_confidence=round(float(best_scores[index]), 6),
                    overlaps_final_detection=int(overlapping_final),
                    x0=coords[0], y0=coords[1], x1=coords[2], y1=coords[3],
                    **rows_for_top3(probs[index], mapping)))
            print(f"{name}: final_kept={len(kept)}, raw_candidates_saved={len(order)}")
            capture.clear()
    finally:
        handle.remove()

    if images == 0:
        raise ValueError(f"No images found in {source}")
    outdir.mkdir(parents=True)
    for filename, rows in (("top3_detected.csv", detected_rows),
                           ("raw_candidates.csv", raw_rows)):
        path = outdir / filename
        if not rows:
            raise RuntimeError(f"No rows to write to {filename}")
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {len(rows)} rows: {path}")
    print("NOTE: raw candidates can overlap; absence from final detections alone does not prove NMS cause.")
    print("NOTE: confidence values are YOLO class scores, not calibrated probabilities.")


if __name__ == "__main__":
    main()

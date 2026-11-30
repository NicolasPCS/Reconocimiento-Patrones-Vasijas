#!/usr/bin/env python3
"""Evalúa detección zero-shot de Grounding DINO contra cajas YOLO, sin clases."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw
from torchvision.ops import box_iou
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "data/no_color_crop_vessels_aug/data.yaml"
MODEL_ID = "IDEA-Research/grounding-dino-tiny"


def get_image_dir(cfg_path, cfg, split):
    value = cfg["val"] if split == "valid" else cfg[split]
    path = Path(value)
    return path.resolve() if path.is_absolute() else (cfg_path.parent / path).resolve()


def read_boxes(path, width, height):
    boxes = []
    if not path.is_file():
        return boxes
    for line in path.read_text().splitlines():
        p = line.split()
        try:
            v = np.asarray([float(x) for x in p[1:]], dtype=np.float32)
            if len(v) == 4:
                x, y, bw, bh = v
                box = [(x-bw/2)*width, (y-bh/2)*height, (x+bw/2)*width, (y+bh/2)*height]
            elif len(v) >= 6 and len(v) % 2 == 0:
                pts = v.reshape(-1, 2) * [width, height]
                lo, hi = pts.min(axis=0), pts.max(axis=0)
                box = [lo[0], lo[1], hi[0], hi[1]]
            else:
                continue
            if box[2] > box[0] and box[3] > box[1]:
                boxes.append(box)
        except (ValueError, IndexError):
            continue
    return boxes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DATA_YAML)
    ap.add_argument("--split", choices=("train", "valid", "test"), default="test")
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--prompt", default="archaeological ceramic pattern.")
    ap.add_argument("--box-threshold", type=float, default=0.25)
    ap.add_argument("--text-threshold", type=float, default=0.20)
    ap.add_argument("--iou", type=float, default=0.50)
    ap.add_argument("--preview", type=int, default=20)
    ap.add_argument("--max-images", type=int, default=0, help="0 procesa todo el split")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = yaml.safe_load(args.data.read_text())
    images_dir = get_image_dir(args.data, cfg, args.split)
    images = sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
    if args.max_images:
        images = images[:args.max_images]
    processor = AutoProcessor.from_pretrained(args.model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(args.model_id).to(device).eval()
    run = ROOT / "experiments/eval_grounding_dino_det" / datetime.now().strftime("%Y%m%d_%H%M%S")
    (run / "previews").mkdir(parents=True)
    total_tp = total_fp = total_fn = preview_count = 0
    predictions = []
    for image_path in images:
        image = Image.open(image_path).convert("RGB")
        w, h = image.size
        inputs = processor(images=image, text=args.prompt, return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = model(**inputs)
        pred = processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, box_threshold=args.box_threshold,
            text_threshold=args.text_threshold, target_sizes=[(h, w)])[0]
        gt = read_boxes(image_path.parent.parent / "labels" / f"{image_path.stem}.txt", w, h)
        boxes = pred["boxes"].detach().cpu()
        scores = pred["scores"].detach().cpu()
        order = torch.argsort(scores, descending=True)
        matched, tp, fp = set(), 0, 0
        for pi in order.tolist():
            if gt:
                ious = box_iou(boxes[pi:pi+1], torch.tensor(gt, dtype=torch.float32))[0]
                for gi in matched:
                    ious[gi] = -1
                value, gi = ious.max(dim=0)
                if float(value) >= args.iou:
                    tp += 1; matched.add(int(gi))
                else:
                    fp += 1
            else:
                fp += 1
            x1, y1, x2, y2 = boxes[pi].tolist()
            predictions.append({"image": image_path.name, "prompt": args.prompt, "score": float(scores[pi]),
                                "x1": x1, "y1": y1, "x2": x2, "y2": y2})
        fn = len(gt) - len(matched)
        total_tp += tp; total_fp += fp; total_fn += fn
        if preview_count < args.preview:
            canvas = image.copy(); draw = ImageDraw.Draw(canvas)
            for x1, y1, x2, y2 in gt:
                draw.rectangle((x1, y1, x2, y2), outline="lime", width=2)
            for box, score in zip(boxes, scores):
                x1, y1, x2, y2 = box.tolist()
                draw.rectangle((x1, y1, x2, y2), outline="red", width=2)
                draw.text((x1, y1), f"{float(score):.2f}", fill="red")
            canvas.save(run / "previews" / f"{image_path.stem}_pred.jpg")
            preview_count += 1
    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_tp + total_fn, 1)
    metrics = {"model": args.model_id, "prompt": args.prompt, "split": args.split,
               "evaluation": "class-agnostic box matching", "iou_threshold": args.iou,
               "box_threshold": args.box_threshold, "text_threshold": args.text_threshold,
               "images": len(images), "tp": total_tp, "fp": total_fp, "fn": total_fn,
               "precision": precision, "recall": recall,
               "f1": 2*precision*recall/max(precision+recall, 1e-12)}
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    with (run / "predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "prompt", "score", "x1", "y1", "x2", "y2"])
        writer.writeheader(); writer.writerows(predictions)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"Salidas: {run}")


if __name__ == "__main__":
    main()

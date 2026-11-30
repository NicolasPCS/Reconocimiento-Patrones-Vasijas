#!/usr/bin/env python3
"""Detecta y recorta vasijas, conservando las anotaciones YOLO."""
import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

MODEL_ID = "IDEA-Research/grounding-dino-tiny"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def resolve_images(root: Path, config_path: Path, value: str) -> Path:
    raw = Path(value)
    cfg = yaml.safe_load(config_path.read_text()) or {}
    base = Path(cfg.get("path", "."))
    if not base.is_absolute():
        base = (root / base).resolve()
    candidates = [raw, base / raw, root / raw]
    candidates += [root / Path(*raw.parts[1:]), root.parent / Path(*raw.parts[1:])]
    return next((p.resolve() for p in candidates if p.is_dir()), (base / raw).resolve())


def parse_label(path: Path):
    rows = []
    if not path.is_file():
        return rows
    for line in path.read_text().splitlines():
        parts = line.split()
        try:
            cls = int(parts[0])
            vals = np.asarray([float(x) for x in parts[1:]], dtype=float)
            if len(vals) == 1:  # Etiqueta de clasificación a nivel de imagen
                rows.append((line, cls, "class", vals))
            elif len(vals) == 4:
                rows.append((line, cls, "box", vals))
            elif len(vals) >= 6 and len(vals) % 2 == 0:
                rows.append((line, cls, "poly", vals))
            else:
                rows.append((line, cls, "raw", vals))
        except (ValueError, IndexError):
            rows.append((line, None, "raw", np.array([])))
    return rows


def annotation_bounds(rows, size):
    w, h = size
    points = []
    for _, _, kind, v in rows:
        if kind == "box":
            x, y, bw, bh = v * [w, h, w, h]
            points.extend([(x - bw / 2, y - bh / 2), (x + bw / 2, y + bh / 2)])
        elif kind == "poly":
            points.extend((v.reshape(-1, 2) * [w, h]).tolist())
    return points


def remap_labels(rows, size, crop):
    w, h = size
    x0, y0, x1, y1 = crop
    cw, ch = x1 - x0, y1 - y0
    output = []
    for original, cls, kind, v in rows:
        if kind in {"class", "raw"}:
            output.append(original)
        elif kind == "box":
            x, y, bw, bh = v * [w, h, w, h]
            xa, xb = np.clip([x - bw / 2 - x0, x + bw / 2 - x0], 0, cw)
            ya, yb = np.clip([y - bh / 2 - y0, y + bh / 2 - y0], 0, ch)
            output.append(f"{cls} {((xa+xb)/2/cw):.8f} {((ya+yb)/2/ch):.8f} {(xb-xa)/cw:.8f} {(yb-ya)/ch:.8f}")
        else:
            p = v.reshape(-1, 2) * [w, h] - [x0, y0]
            p /= [cw, ch]
            p = np.clip(p, 0, 1).reshape(-1)
            output.append(str(cls) + " " + " ".join(f"{z:.8f}" for z in p))
    return "\n".join(output) + ("\n" if output else "")


def draw_annotations(image, rows, size, crop=None):
    d = ImageDraw.Draw(image)
    w, h = size
    x0, y0 = crop[:2] if crop else (0, 0)
    cw, ch = image.size
    for _, cls, kind, v in rows:
        if kind == "box":
            x, y, bw, bh = v * [w, h, w, h]
            d.rectangle((x-x0-bw/2, y-y0-bh/2, x-x0+bw/2, y-y0+bh/2), outline="lime", width=2)
        elif kind == "poly":
            p = v.reshape(-1, 2) * [w, h] - [x0, y0]
            d.polygon([tuple(x) for x in p], outline="lime", width=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", type=Path, default=Path("/home/isipiran/Reconocimiento-Patrones-Vasijas/v2/experiments/build_versions/no_color"))
    ap.add_argument("--output-dir", type=Path, default=Path("/home/isipiran/Reconocimiento-Patrones-Vasijas/v2/data/no_color_crop_vessels"))
    ap.add_argument("--margin", type=float, default=0.15)
    ap.add_argument("--box-threshold", type=float, default=0.25)
    ap.add_argument("--text-prompt", default="ceramic pottery vessel.")
    ap.add_argument("--device", default=None)
    ap.add_argument("--preview", type=int, default=20)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    root, out = args.input_dir.resolve(), args.output_dir.resolve()
    if root == out or root in out.parents:
        ap.error("--output-dir debe estar fuera del dataset de entrada")
    if out.exists():
        if not args.overwrite:
            ap.error(f"ya existe {out}; usa --overwrite para reemplazarlo")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    cfg_path = root / "data.yaml"
    cfg = yaml.safe_load(cfg_path.read_text()) or {}
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(device).eval()
    split_dirs = {}
    for split, key in (("train", "train"), ("valid", "val"), ("test", "test")):
        value = cfg.get(key, cfg.get("valid") if split == "valid" else None)
        if not value:
            continue
        images_dir = resolve_images(root, cfg_path, str(value))
        split_dirs[split] = images_dir
    manifest, previews = [], 0
    for split, images_dir in split_dirs.items():
        label_dir = images_dir.parent / "labels"
        dest_images, dest_labels = out / split / "images", out / split / "labels"
        dest_images.mkdir(parents=True, exist_ok=True)
        dest_labels.mkdir(parents=True, exist_ok=True)
        for image_path in sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS):
            rel = image_path.relative_to(images_dir)
            label_path = label_dir / rel.with_suffix(".txt")
            rows = parse_label(label_path)
            with Image.open(image_path) as source:
                image = source.convert("RGB")
            w, h = image.size
            inputs = processor(images=image, text=args.text_prompt, return_tensors="pt").to(device)
            with torch.inference_mode():
                result = model(**inputs)
            detections = processor.post_process_grounded_object_detection(
                result, inputs.input_ids, box_threshold=args.box_threshold,
                text_threshold=args.box_threshold, target_sizes=[(h, w)]
            )[0]
            boxes = detections["boxes"].detach().cpu().numpy()
            scores = detections["scores"].detach().cpu().numpy()
            if len(boxes):
                def rank(i):
                    x0, y0, x1, y1 = boxes[i]
                    area = max(0, x1-x0) * max(0, y1-y0) / (w*h)
                    dist = math.hypot((x0+x1)/2-w/2, (y0+y1)/2-h/2) / math.hypot(w/2, h/2)
                    return scores[i] * (0.5 + 0.5*math.sqrt(area)) * (1.5 - min(1, dist))
                best = max(range(len(boxes)), key=rank)
                bx0, by0, bx1, by1 = boxes[best]
                confidence = float(scores[best])
                x0, y0 = bx0 - args.margin*(bx1-bx0), by0 - args.margin*(by1-by0)
                x1, y1 = bx1 + args.margin*(bx1-bx0), by1 + args.margin*(by1-by0)
                ann = annotation_bounds(rows, (w, h))
                if ann:
                    x0, y0 = min(x0, min(p[0] for p in ann)), min(y0, min(p[1] for p in ann))
                    x1, y1 = max(x1, max(p[0] for p in ann)), max(y1, max(p[1] for p in ann))
                crop = (max(0, math.floor(x0)), max(0, math.floor(y0)), min(w, math.ceil(x1)), min(h, math.ceil(y1)))
                crop = (min(crop[0], max(0, math.floor(min((p[0] for p in ann), default=crop[0])))),
                        min(crop[1], max(0, math.floor(min((p[1] for p in ann), default=crop[1])))),
                        max(crop[2], min(w, math.ceil(max((p[0] for p in ann), default=crop[2])))),
                        max(crop[3], min(h, math.ceil(max((p[1] for p in ann), default=crop[3])))))
                status = "expanded_for_annotations" if ann and (crop[0] < max(0, math.floor(x0)) or crop[1] < max(0, math.floor(y0)) or crop[2] > min(w, math.ceil(x1)) or crop[3] > min(h, math.ceil(y1))) else "cropped"
                cropped = image.crop(crop)
                label_text = remap_labels(rows, (w, h), crop)
            else:
                crop, confidence, status, cropped = (0, 0, w, h), None, "no_detection", image
                label_text = label_path.read_text() if label_path.is_file() else ""
            dst = dest_images / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            cropped.save(dst)
            if label_text:
                lp = dest_labels / rel.with_suffix(".txt")
                lp.parent.mkdir(parents=True, exist_ok=True)
                lp.write_text(label_text)
            manifest.append({"split": split, "image": rel.as_posix(), "crop_xyxy": list(crop), "confidence": confidence, "status": status, "source_size": [w, h], "output_size": list(cropped.size)})
            if previews < args.preview:
                preview = Image.new("RGB", (w + cropped.width, max(h, cropped.height)), "white")
                original = image.copy()
                draw_annotations(original, rows, (w, h))
                if confidence is not None:
                    ImageDraw.Draw(original).rectangle(tuple(boxes[best]), outline="red", width=3)
                preview.paste(original, (0, 0))
                right = cropped.copy()
                draw_annotations(right, rows, (w, h), crop)
                preview.paste(right, (w, 0))
                pd = out / "previews" / f"{split}_{rel.stem}_preview.jpg"
                pd.parent.mkdir(parents=True, exist_ok=True)
                preview.save(pd, quality=90)
                previews += 1
    new_cfg = dict(cfg)
    new_cfg.update(path=".", train="train/images", val="valid/images", test="test/images")
    (out / "data.yaml").write_text(yaml.safe_dump(new_cfg, sort_keys=False, allow_unicode=True))
    (out / "crop_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

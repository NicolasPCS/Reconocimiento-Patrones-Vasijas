#!/usr/bin/env python3
"""Evaluación foto por foto de detectores y segmentadores entrenados en v2."""
import argparse
import csv
import html
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
V3 = HERE.parent
V2 = V3.parent / "v2"
V2_SCRIPTS = V2 / "scripts"
DEFAULT_DATA = V2 / "data/no_color_crop_vessels/data.yaml"
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
sys.path.insert(0, str(V2_SCRIPTS))


def split_path(data_yaml, cfg, split):
    root = Path(cfg.get("path", data_yaml.parent))
    if not root.is_absolute():
        root = data_yaml.parent / root
    value = cfg.get(split, cfg.get("val") if split == "valid" else None)
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def view_info(path):
    match = re.match(r"^(.+?)_([A-H])(?:_|$)", path.stem)
    return (match.group(1), match.group(2)) if match else (path.stem, "unknown")


def read_gt(path, width, height):
    from evaluate_segmentation_views import parse_label
    instances = parse_label(path, width, height)
    for obj in instances:
        ys, xs = np.where(obj["mask"])
        obj["box"] = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=float)
    return instances


def discover_models():
    specs = []
    roots = [
        ("det", "yolo", "train_yolov11_det_100epochs/runs/**/weights/best.pt"),
        ("det", "yolo", "train_yolov11_det_500epochs/runs/**/weights/best.pt"),
        ("det", "rtdetr", "train_rtdetr_det/**/weights/best.pt"),
        ("det", "rtdetr", "train_rtdetr_x_det/**/weights/best.pt"),
        ("det", "dinov3", "train_dinov3_det/**/best.pt"),
        ("seg", "yolo_seg", "train_yolov11_seg/**/weights/best.pt"),
        ("seg", "maskrcnn", "train_maskrcnn_seg/**/weights/best.pt"),
        ("seg", "dinov3_seg", "train_dinov3_seg/**/weights/best.pt"),
        ("seg", "rfdetr_seg", "train_rfdetr_seg/**/checkpoint_best_ema.pth"),
    ]
    for task, backend, pattern in roots:
        for checkpoint in sorted((V2 / "experiments").glob(pattern)):
            rel = checkpoint.relative_to(V2 / "experiments").parts
            specs.append(("_".join(rel[:2]), task, backend, checkpoint))
    sam = sorted((V2 / "experiments").glob("train_sam_mask_decoder/**/weights/best_mask_decoder.pt"))
    if sam:
        checkpoint = sam[-1]
        rel = checkpoint.relative_to(V2 / "experiments").parts
        specs.append(("_".join(rel[:2]), "seg", "sam", checkpoint))
    return specs


def parse_spec(value):
    try:
        name, task, backend, checkpoint = value.split("=", 3)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Usa NAME=det|seg=BACKEND=CHECKPOINT") from exc
    path = Path(checkpoint).expanduser()
    if not path.is_absolute():
        path = (V2 / path).resolve()
    return name, task, backend, path


class Model:
    def __init__(self, spec, nclasses, device, sam_base):
        self.name, self.task, self.backend, checkpoint = spec
        self.sam_oracle = self.backend == "sam"
        if self.task == "det":
            from evaluate_detectors_by_size import Detector
            self.predictor = Detector(self.backend, checkpoint, nclasses, device)
        else:
            from evaluate_segmentation_views import Predictor
            self.predictor = Predictor((self.name, self.backend, checkpoint), nclasses, device, sam_base)

    def predict(self, path, gt, conf, imgsz, nms_iou):
        if self.task == "det":
            with Image.open(path) as im:
                w, h = im.size
            return [{"class_id": p["class_id"], "score": p["confidence"],
                     "box": np.asarray(p["box"]) * [w, h, w, h]} 
                    for p in self.predictor.predict(path, imgsz, nms_iou) if p["confidence"] >= conf]
        preds = self.predictor.predict(path, gt, conf, imgsz)
        out = []
        for p in preds:
            mask = np.asarray(p["mask"], dtype=bool)
            ys, xs = np.where(mask)
            if not len(xs):
                continue
            out.append({"class_id": int(p["class_id"]), "score": float(p["score"]),
                        "mask": mask, "box": np.array([xs.min(), ys.min(), xs.max()+1, ys.max()+1]),
                        "oracle_gt_index": p.get("oracle_gt_index")})
        return out


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    return inter / max(area_a + area_b - inter, 1e-12)


def mask_iou(a, b):
    return np.logical_and(a, b).sum() / max(np.logical_or(a, b).sum(), 1)


def match(gt, pred, threshold, use_masks, oracle=False):
    if oracle:
        matches, fp, fn = [], [], []
        for pi, p in enumerate(pred):
            i = p["oracle_gt_index"]
            score = mask_iou(gt[i]["mask"], p["mask"])
            if score >= threshold: matches.append((i, pi, score))
            else: fp.append(pi); fn.append(i)
        missed = set(range(len(gt))) - {x[0] for x in matches} - set(fn)
        return matches, fp, sorted(set(fn) | missed)
    overlap = mask_iou if use_masks else box_iou
    candidates = sorted(((overlap(g["mask" if use_masks else "box"], p["mask" if use_masks else "box"]), gi, pi)
                         for gi, g in enumerate(gt) for pi, p in enumerate(pred)
                         if g["class_id"] == p["class_id"]), reverse=True)
    used_g, used_p, matches = set(), set(), []
    for score, gi, pi in candidates:
        if score < threshold: break
        if gi not in used_g and pi not in used_p:
            used_g.add(gi); used_p.add(pi); matches.append((gi, pi, score))
    return matches, sorted(set(range(len(pred))) - used_p), sorted(set(range(len(gt))) - used_g)


def metrics(tp, fp, fn):
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-12)}


def draw_panel(path, gt, pred, names, use_masks, title):
    image = Image.open(path).convert("RGB")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    font = load_font(33)
    for obj in gt:
        if use_masks:
            mask = Image.fromarray(obj["mask"].astype(np.uint8) * 70, "L")
            color = Image.new("RGBA", image.size, (40, 220, 75, 0)); color.putalpha(mask)
            overlay = Image.alpha_composite(overlay, color); d = ImageDraw.Draw(overlay)
        x1, y1, x2, y2 = obj["box"]
        d.rectangle((x1, y1, x2, y2), outline=(40, 220, 75, 255), width=5)
        text = names.get(obj["class_id"], str(obj["class_id"]))
        d.text((x1, y1), text, font=font, fill="black", stroke_width=4,
               stroke_fill=(40, 220, 75, 255))
    for obj in pred:
        if use_masks:
            mask = Image.fromarray(obj["mask"].astype(np.uint8) * 70, "L")
            color = Image.new("RGBA", image.size, (30, 130, 255, 0)); color.putalpha(mask)
            overlay = Image.alpha_composite(overlay, color); d = ImageDraw.Draw(overlay)
        x1, y1, x2, y2 = obj["box"]
        d.rectangle((x1, y1, x2, y2), outline=(30, 130, 255, 255), width=5)
        text = f"{names.get(obj['class_id'], obj['class_id'])} {obj['score']:.2f}"
        d.text((x1, max(0, y1 - 36)), text, font=font, fill="black", stroke_width=4,
               stroke_fill=(30, 130, 255, 255))
    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


def load_font(size):
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def wrap_text(draw, text, font, max_width):
    lines, current = [], ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if current and draw.textlength(candidate, font=font) > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def write_csv(path, rows):
    if not rows: return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA, help="data.yaml de v2")
    ap.add_argument("--model", action="append", type=parse_spec,
                    help="Repetible: NAME=det|seg=BACKEND=CHECKPOINT; por defecto descubre checkpoints v2")
    ap.add_argument("--device", default="0")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5, help="IoU de emparejamiento de instancias")
    ap.add_argument("--nms-iou", type=float, default=0.7)
    ap.add_argument("--sam-base-checkpoint", type=Path,
                    default=V2 / "checkpoints/sam_vit_b_01ec64.pth")
    ap.add_argument("--max-images", type=int, default=0, help="Límite opcional para smoke test")
    ap.add_argument("--examples-only", action="store_true",
                    help="Guardar solo algunos aciertos y errores, en vez de todas las fotos")
    ap.add_argument("--output-dir", type=Path)
    args = ap.parse_args()

    data_yaml = args.data.expanduser().resolve(); cfg = yaml.safe_load(data_yaml.read_text())
    names = cfg["names"]
    class_names = {int(k): str(v) for k, v in names.items()} if isinstance(names, dict) else dict(enumerate(names))
    test_dir = split_path(data_yaml, cfg, "test")
    images = sorted(p for p in test_dir.rglob("*") if p.suffix.lower() in EXTS)
    if args.max_images: images = images[:args.max_images]
    if not images: raise FileNotFoundError(f"No hay imágenes de test en {test_dir}")
    specs = args.model or discover_models()
    if not specs: raise FileNotFoundError("No se encontraron checkpoints de modelos en v2/experiments")
    out = args.output_dir or V3 / "experiments/ceramics_photo_review" / datetime.now().strftime("%Y%m%d_%H%M%S")
    if not out.is_absolute(): out = (V3 / out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    all_images, by_view, by_model, errors, gallery = [], [], [], [], []

    for spec in specs:
        name, task, backend, checkpoint = spec
        print(f"Evaluando {name} [{task}/{backend}] en {len(images)} fotos test", flush=True)
        if not checkpoint.is_file():
            errors.append({"model": name, "backend": backend, "error": f"No existe checkpoint: {checkpoint}"}); continue
        try:
            model = Model(spec, len(class_names), args.device, args.sam_base_checkpoint)
        except Exception as exc:
            errors.append({"model": name, "backend": backend, "error": f"{type(exc).__name__}: {exc}"}); continue
        use_masks = task == "seg"
        records = []
        for idx, path in enumerate(images, 1):
            with Image.open(path) as im: width, height = im.size
            label = test_dir.parent / "labels" / path.relative_to(test_dir).with_suffix(".txt")
            gt = read_gt(label, width, height)
            try:
                pred = model.predict(path, gt, args.conf, args.imgsz, args.nms_iou)
                matched, fp, fn = match(gt, pred, args.iou, use_masks, model.sam_oracle)
            except Exception as exc:
                errors.append({"model": name, "backend": backend,
                               "error": f"{path.name}: {type(exc).__name__}: {exc}"}); records = []; break
            image_metrics = metrics(len(matched), len(fp), len(fn))
            class_tp = Counter(gt[gi]["class_id"] for gi, _, _ in matched)
            class_predictions = Counter(obj["class_id"] for obj in pred)
            image_classes = set(class_tp) | set(class_predictions) | {obj["class_id"] for obj in gt}
            class_precision = {
                class_names.get(cls, str(cls)): {
                    "precision": class_tp[cls] / class_predictions[cls] if class_predictions[cls] else None,
                    "tp": class_tp[cls], "predictions": class_predictions[cls],
                    "ground_truth": sum(obj["class_id"] == cls for obj in gt),
                }
                for cls in sorted(image_classes)
            }
            artifact, view = view_info(path)
            status = ("success" if not fp and not fn else "partial" if matched else
                      "miss" if gt else "false_positive" if pred else "empty_correct")
            row = {"model": name, "task": task, "backend": backend, "image": path.name,
                   "image_path": str(path), "artifact_id": artifact, "view": view,
                   "gt_instances": len(gt), "pred_instances": len(pred), "tp": len(matched),
                   "fp": len(fp), "fn": len(fn), "mean_matched_iou": float(np.mean([m[2] for m in matched])) if matched else 0.0,
                   **image_metrics, "class_precision": json.dumps(class_precision, ensure_ascii=False),
                   "status": status, "oracle_gt_box": model.sam_oracle}
            records.append({"row": row, "path": path, "gt": gt, "pred": pred,
                            "class_precision": class_precision})
            if idx % 20 == 0 or idx == len(images): print(f"  {idx}/{len(images)}", flush=True)
        if not records: continue
        all_images.extend(record["row"] for record in records)
        total_tp = sum(r["row"]["tp"] for r in records)
        total_fp = sum(r["row"]["fp"] for r in records)
        total_fn = sum(r["row"]["fn"] for r in records)
        model_precision = total_tp / max(total_tp + total_fp, 1)
        by_model.append({"model": name, "task": task, "backend": backend, "images": len(records),
                         "tp": total_tp, "fp": total_fp, "fn": total_fn,
                         **metrics(total_tp, total_fp, total_fn), "oracle_gt_box": model.sam_oracle})
        for view in sorted({r["row"]["view"] for r in records}):
            subset = [r["row"] for r in records if r["row"]["view"] == view]
            tp, fp, fn = (sum(row[k] for row in subset) for k in ("tp", "fp", "fn"))
            by_view.append({"model": name, "task": task, "backend": backend, "view": view,
                            "images": len(subset), "artifacts": len({r["artifact_id"] for r in subset}),
                            "tp": tp, "fp": fp, "fn": fn, **metrics(tp, fp, fn),
                            "mean_image_f1": float(np.mean([r["f1"] for r in subset])),
                            "oracle_gt_box": model.sam_oracle})

        if args.examples_only:
            correct = sorted((r for r in records if r["row"]["status"] == "success"),
                             key=lambda r: (-r["row"]["f1"], r["path"].name))[:4]
            failed = sorted((r for r in records if r["row"]["status"] in {"miss", "false_positive", "partial"}),
                            key=lambda r: (r["row"]["f1"], r["path"].name))[:4]
            chosen = correct + failed
        else:
            chosen = records
        model_dir = out / "examples" / re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
        model_dir.mkdir(parents=True, exist_ok=True)
        for rec in chosen:
            row = rec["row"]
            left = draw_panel(rec["path"], rec["gt"], [], class_names, use_masks, "Ground truth")
            right = draw_panel(rec["path"], [], rec["pred"], class_names, use_masks, "Predicción")
            target_h = max(left.height, right.height)
            header_height = 135
            canvas = Image.new("RGB", (left.width + right.width, target_h + header_height), "white")
            canvas.paste(left, (0, header_height)); canvas.paste(right, (left.width, header_height))
            draw = ImageDraw.Draw(canvas)
            title_font, text_font = load_font(37), load_font(31)
            draw.text((10, 4), f"{rec['path'].name} | {name} | vista {row['view']} | {row['status']}",
                      fill="black", font=title_font)
            draw.text((10, 53), f"Precisión global del modelo (test): {model_precision:.3f} | "
                      f"Precisión en esta foto: {row['precision']:.3f} | "
                      f"TP={row['tp']} FP={row['fp']} FN={row['fn']}", fill="black", font=text_font)
            draw.text((max(10, left.width // 2 - 90), 96), "Ground truth", fill="black", font=text_font)
            draw.text((left.width + max(10, right.width // 2 - 90), 96), "Predicción", fill="black", font=text_font)
            per_class = []
            for class_name, stats in rec["class_precision"].items():
                value = "n/d" if stats["precision"] is None else f"{stats['precision']:.2f}"
                per_class.append(f"{class_name}: P={value} ({stats['tp']}/{stats['predictions']} TP/pred)")
            footer = "Precisión por clase en esta foto: " + ("; ".join(per_class) if per_class else "sin instancias")
            footer_lines = wrap_text(draw, footer, text_font, canvas.width - 16)
            footer_top = header_height + target_h + 12
            footer_line_height = 38
            expanded = Image.new("RGB", (canvas.width, footer_top + len(footer_lines) * footer_line_height + 16), "white")
            expanded.paste(canvas, (0, 0))
            footer_draw = ImageDraw.Draw(expanded)
            for line_no, line in enumerate(footer_lines):
                footer_draw.text((10, footer_top + line_no * footer_line_height), line, fill="black", font=text_font)
            canvas = expanded
            dest = model_dir / f"{rec['path'].stem}_{row['status']}.jpg"
            canvas.save(dest, quality=92)
            gallery.append({"model": name, "task": task, "view": row["view"], "status": row["status"],
                            "precision": row["precision"], "model_precision": model_precision,
                            "recall": row["recall"], "image": dest.relative_to(out).as_posix()})
        del model

    write_csv(out / "per_image.csv", all_images)
    write_csv(out / "metrics_by_view.csv", by_view)
    write_csv(out / "summary_by_model.csv", by_model)
    write_csv(out / "model_errors.csv", errors)
    write_csv(out / "visual_examples.csv", gallery)
    cards = "\n".join(f'<section><h3>{html.escape(x["model"])} | vista {html.escape(x["view"])} | {html.escape(x["status"])}</h3><p>Precisión foto {x["precision"]:.3f} · precisión global modelo {x["model_precision"]:.3f} · recall foto {x["recall"]:.3f}</p><img src="{html.escape(x["image"])}"></section>' for x in gallery)
    (out / "index.html").write_text("<!doctype html><meta charset='utf-8'><title>Revisión foto por foto</title><style>body{font:15px sans-serif;margin:20px}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(520px,1fr));gap:16px}section{border:1px solid #bbb;padding:10px}section h3{font-size:14px;overflow-wrap:anywhere}img{width:100%;height:auto}p{color:#444}</style><h1>Revisión foto por foto: detección y segmentación</h1><p>Cada panel compara la anotación y la predicción de una foto. Verde: ground truth. Azul: predicción. El nombre incluye la vista inferida A-H. SAM recibe una caja ground-truth por instancia; no es comparable con detección automática.</p><main>" + cards + "</main>", encoding="utf-8")
    config = {"data_yaml": str(data_yaml), "test_images": len(images), "confidence": args.conf,
              "matching_iou": args.iou, "imgsz": args.imgsz, "nms_iou": args.nms_iou,
              "view_source": "letra A-H del nombre: <artifact>_<view>_...; requiere validación del significado arqueológico",
              "sam_protocol": "una caja ground-truth por instancia; segmentación oracle, no end-to-end",
              "models": [{"name": n, "task": t, "backend": b, "checkpoint": str(p)} for n,t,b,p in specs]}
    (out / "run_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    print(f"Resultados: {out}\nGalería: {out / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()

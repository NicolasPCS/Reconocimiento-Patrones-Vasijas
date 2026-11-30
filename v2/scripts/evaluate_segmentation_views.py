#!/usr/bin/env python3
"""Evalua segmentadores en test y resume resultados por vista de vasija."""
import argparse
import csv
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/no_color_crop_vessels_aug/data.yaml"
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
sys.path.insert(0, str(Path(__file__).resolve().parent))


def parse_model(value):
    try:
        name, backend, path = value.split("=", 2)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Formato: NAME=BACKEND=CHECKPOINT") from exc
    if backend not in {"yolo_seg", "maskrcnn", "dinov3_seg", "sam", "rfdetr_seg"}:
        raise argparse.ArgumentTypeError(f"Backend no soportado: {backend}")
    path = Path(path)
    return name, backend, path if path.is_absolute() else (ROOT / path).resolve()


def resolve_split(data_yaml, cfg, split):
    root = Path(cfg.get("path", data_yaml.parent))
    if not root.is_absolute():
        root = data_yaml.parent / root
    value = cfg.get(split, cfg.get("val") if split == "valid" else None)
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def parse_label(path, width, height):
    instances = []
    if not path.is_file():
        return instances
    for line in path.read_text().splitlines():
        p = line.split()
        try:
            cls, v = int(float(p[0])), np.asarray([float(x) for x in p[1:]], np.float32)
        except (ValueError, IndexError):
            continue
        if not np.isfinite(v).all():
            continue
        if len(v) == 4:
            x, y, w, h = v
            pts = np.array([[x-w/2, y-h/2], [x+w/2, y-h/2],
                            [x+w/2, y+h/2], [x-w/2, y+h/2]], np.float32)
        elif len(v) >= 6 and len(v) % 2 == 0:
            pts = v.reshape(-1, 2).copy()
        else:
            continue
        pts *= np.array([width, height], np.float32)
        pts[:, 0] = np.clip(pts[:, 0], 0, width - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, height - 1)
        mask = Image.new("L", (width, height), 0)
        ImageDraw.Draw(mask).polygon([tuple(x) for x in pts], fill=1)
        mask = np.asarray(mask, dtype=bool)
        if mask.any():
            instances.append({"class_id": cls, "mask": mask, "score": 1.0})
    return instances


def view_info(path):
    match = re.match(r"^(.+?)_([A-Z])(?:_|$)", path.stem)
    return (match.group(1), match.group(2)) if match else (path.stem, "unknown")


class Predictor:
    def __init__(self, spec, classes, device, sam_base=None):
        self.name, self.backend, self.path = spec
        self.device = device
        if self.backend == "yolo_seg":
            from ultralytics import YOLO
            self.model = YOLO(str(self.path))
        elif self.backend == "rfdetr_seg":
            from rfdetr import RFDETRSegMedium, RFDETRSegSmall
            # Selecciona la variante de acuerdo al nombre del experimento.
            cls = RFDETRSegMedium if "medium" in self.name.lower() else RFDETRSegSmall
            self.model = cls(pretrain_weights=str(self.path))
        elif self.backend == "sam":
            import torch
            from segment_anything import sam_model_registry
            if sam_base is None:
                raise ValueError("SAM requiere --sam-base-checkpoint con los pesos base oficiales")
            self.device = torch.device("cuda:0" if device == "0" else device)
            state = torch.load(self.path, map_location="cpu")
            self.model = sam_model_registry["vit_b"](checkpoint=str(sam_base))
            self.model.mask_decoder.load_state_dict(state["mask_decoder_state_dict"])
            self.model.to(self.device).eval()
            from segment_anything.utils.transforms import ResizeLongestSide
            self.transform = ResizeLongestSide(self.model.image_encoder.img_size)
            self.torch = torch
        elif self.backend == "dinov3_seg":
            import torch
            from train_dinov3_seg import build_model
            state = torch.load(self.path, map_location="cpu", weights_only=True)
            self.device = torch.device("cuda:0" if device == "0" else device)
            self.model = build_model(classes, state["model_id"], False, int(state.get("min_size", 384)))
            self.model.load_state_dict(state["model"])
            self.model.to(self.device).eval()
            self.torch = torch
        else:
            import torch
            import train_maskrcnn_seg
            train_maskrcnn_seg.PRETRAINED = False
            state = torch.load(self.path, map_location="cpu", weights_only=True)
            self.device = torch.device("cuda:0" if device == "0" else device)
            self.model = train_maskrcnn_seg.build_model(classes)
            self.model.load_state_dict(state["model_state_dict"])
            self.model.to(self.device).eval()
            self.torch = torch

    def predict(self, path, gt, conf, imgsz):
        if self.backend == "sam":
            return self._predict_sam(path, gt)
        if self.backend == "yolo_seg":
            result = self.model.predict(str(path), imgsz=imgsz, conf=conf, device=self.device,
                                        retina_masks=True, verbose=False, max_det=300)[0]
            if result.masks is None or result.boxes is None:
                return []
            masks = result.masks.data.cpu().numpy() > 0.5
            classes = result.boxes.cls.cpu().numpy().astype(int)
            scores = result.boxes.conf.cpu().numpy()
            return [{"class_id": int(c), "score": float(s), "mask": resize_mask(m, path)}
                    for c, s, m in zip(classes, scores, masks)]
        if self.backend == "rfdetr_seg":
            result = self.model.predict(str(path), threshold=conf)
            masks = np.asarray(result.mask)
            classes, scores, boxes = result.class_id, result.confidence, result.xyxy
            return [{"class_id": int(c), "score": float(s),
                     "mask": resize_mask(m, path)} for c, s, m in zip(classes, scores, masks)]
        from torchvision.transforms.functional import to_tensor
        with Image.open(path) as im:
            image = to_tensor(im.convert("RGB")).to(self.device)
            width, height = im.size
        with self.torch.inference_mode():
            result = self.model([image])[0]
        masks = result["masks"][:, 0].cpu().numpy() >= 0.5
        classes = result["labels"].cpu().numpy().astype(int) - 1
        scores = result["scores"].cpu().numpy()
        return [{"class_id": int(c), "score": float(s), "mask": m}
                for c, s, m in zip(classes, scores, masks) if s >= conf]

    def _predict_sam(self, path, gt):
        if not gt:
            return []
        from segment_anything.utils.transforms import ResizeLongestSide
        with Image.open(path) as im:
            rgb = np.asarray(im.convert("RGB"))
        h, w = rgb.shape[:2]
        resized = self.transform.apply_image(rgb)
        tensor = self.torch.as_tensor(resized, device=self.device).permute(2, 0, 1).contiguous()
        boxes = []
        for obj in gt:
            ys, xs = np.where(obj["mask"])
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
        boxes = self.transform.apply_boxes(np.asarray(boxes), (h, w))
        with self.torch.inference_mode():
            embedding = self.model.image_encoder(self.model.preprocess(tensor)[None])
            box_tensor = self.torch.as_tensor(boxes, dtype=self.torch.float32, device=self.device)
            sparse, dense = self.model.prompt_encoder(points=None, boxes=box_tensor, masks=None)
            low, _ = self.model.mask_decoder(image_embeddings=embedding,
                image_pe=self.model.prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense, multimask_output=False)
            masks = self.model.postprocess_masks(low, resized.shape[:2], (h, w))[:, 0].sigmoid() >= 0.5
        return [{"class_id": obj["class_id"], "score": 1.0, "mask": mask.cpu().numpy(),
                 "oracle_gt_index": i} for i, (obj, mask) in enumerate(zip(gt, masks))]


def resize_mask(mask, image_path):
    with Image.open(image_path) as im:
        size = im.size
    return np.asarray(Image.fromarray((mask > 0).astype(np.uint8) * 255).resize(size, Image.Resampling.NEAREST)) > 0


def mask_iou(a, b):
    inter = np.logical_and(a, b).sum()
    return float(inter / max(np.logical_or(a, b).sum(), 1))


def match_image(gt, pred, iou_thresh, sam=False):
    if sam:
        matched, fp, fn = [], [], []
        for p in pred:
            i = p["oracle_gt_index"]
            score = mask_iou(gt[i]["mask"], p["mask"])
            if score >= iou_thresh:
                matched.append((i, p, score))
            else:
                fp.append(i); fn.append(i)
        fn.extend(range(len(pred), len(gt)))
        return matched, fp, fn
    candidates = sorted(((mask_iou(g["mask"], p["mask"]), gi, pi)
                         for gi, g in enumerate(gt) for pi, p in enumerate(pred)
                         if g["class_id"] == p["class_id"]), reverse=True)
    used_g, used_p, matched = set(), set(), []
    for score, gi, pi in candidates:
        if score < iou_thresh:
            break
        if gi not in used_g and pi not in used_p:
            used_g.add(gi); used_p.add(pi); matched.append((gi, pred[pi], score))
    return matched, [i for i in range(len(pred)) if i not in used_p], [i for i in range(len(gt)) if i not in used_g]


def metrics(tp, fp, fn, ious):
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r,
            "f1": 2*p*r/max(p+r, 1e-12), "mean_matched_mask_iou": float(np.mean(ious)) if ious else 0.0}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--model", action="append", type=parse_model, help="NAME=BACKEND=CHECKPOINT; repetir por modelo")
    ap.add_argument("--sam-base-checkpoint", type=Path, default=ROOT / "checkpoints/sam_vit_b_01ec64.pth")
    ap.add_argument("--device", default="0")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--mask-iou", type=float, default=0.5)
    ap.add_argument("--output-dir", type=Path)
    ap.add_argument("--max-images", type=int, default=0)
    args = ap.parse_args()

    data_yaml = args.data.resolve()
    cfg = yaml.safe_load(data_yaml.read_text())
    names = cfg["names"]
    class_names = {int(k): str(v) for k, v in names.items()} if isinstance(names, dict) else dict(enumerate(names))
    test_dir = resolve_split(data_yaml, cfg, "test")
    images = sorted(p for p in test_dir.rglob("*") if p.suffix.lower() in EXTS)
    if args.max_images:
        images = images[:args.max_images]
    if not images:
        raise FileNotFoundError(f"No hay imagenes test en {test_dir}")
    models = args.model or []
    if not models:
        patterns = [("yolo_seg", "train_yolov11_seg/**/weights/best.pt"),
                    ("maskrcnn", "train_maskrcnn_seg/**/weights/best.pt"),
                    ("dinov3_seg", "train_dinov3_seg/**/weights/best.pt"),
                    ("rfdetr_seg", "train_rfdetr_seg/**/checkpoint_best_ema.pth"),
                    ("sam", "train_sam_mask_decoder/**/weights/best_mask_decoder.pt")]
        for backend, pattern in patterns:
            for path in sorted((ROOT / "experiments").glob(pattern)):
                rel = path.relative_to(ROOT / "experiments").parts
                models.append(("_".join(rel[:2]) if len(rel) > 1 else rel[0], backend, path))
    if not models:
        raise FileNotFoundError("No se encontraron checkpoints compatibles; usa --model NAME=BACKEND=CHECKPOINT")
    out = args.output_dir or ROOT / "experiments/evaluate_segmentation_views" / datetime.now().strftime("%Y%m%d_%H%M%S")
    if not out.is_absolute():
        out = (ROOT / out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    all_summary, by_view, by_class, per_image, consistency, model_errors = [], [], [], [], [], []
    for spec in models:
        name, backend, checkpoint = spec
        if not checkpoint.is_file():
            raise FileNotFoundError(f"No existe checkpoint: {checkpoint}")
        print(f"Evaluando {name} [{backend}] en {len(images)} imágenes test", flush=True)
        try:
            predictor = Predictor(spec, len(class_names), args.device, args.sam_base_checkpoint)
        except Exception as exc:
            model_errors.append({"model": name, "backend": backend, "checkpoint": str(checkpoint),
                                 "error": f"{type(exc).__name__}: {exc}"})
            print(f"  ERROR al cargar {name}; se omite y continúan los otros modelos: {exc}", flush=True)
            continue
        records = []
        failed = None
        for n, path in enumerate(images, 1):
            with Image.open(path) as im:
                w, h = im.size
            gt = parse_label(test_dir.parent / "labels" / path.relative_to(test_dir).with_suffix(".txt"), w, h)
            try:
                pred = predictor.predict(path, gt, args.conf, args.imgsz)
            except Exception as exc:
                failed = f"{type(exc).__name__}: {exc}"
                break
            pred = [p for p in pred if p["score"] >= args.conf]
            matched, fp_idx, fn_idx = match_image(gt, pred, args.mask_iou, backend == "sam")
            artifact, view = view_info(path)
            row = {"model": name, "backend": backend, "image": path.name, "artifact_id": artifact, "view": view,
                   "gt_instances": len(gt), "pred_instances": len(pred), "tp": len(matched),
                   "fp": len(fp_idx), "fn": len(fn_idx),
                   **metrics(len(matched), len(fp_idx), len(fn_idx), [m[2] for m in matched])}
            gt_classes = {o["class_id"] for o in gt}
            pred_classes = {p["class_id"] for p in pred}
            row["gt_classes"] = ";".join(class_names.get(c, str(c)) for c in sorted(gt_classes))
            row["pred_classes"] = ";".join(class_names.get(c, str(c)) for c in sorted(pred_classes))
            union = gt_classes | pred_classes
            row["class_set_jaccard"] = (None if backend == "sam" else
                                         len(gt_classes & pred_classes) / len(union) if union else 1.0)
            records.append((row, gt, pred, matched))
            if n % 20 == 0 or n == len(images):
                print(f"  {n}/{len(images)}", flush=True)
        if failed:
            model_errors.append({"model": name, "backend": backend, "checkpoint": str(checkpoint),
                                 "error": failed})
            print(f"  ERROR durante inferencia de {name}; se omite: {failed}", flush=True)
            del predictor
            continue

        all_summary.append({"model": name, "backend": backend, "split": "test", "images": len(images),
                            "prompt_mode": "ground_truth_box" if backend == "sam" else "model_prediction",
                            **metrics(sum(r[0]["tp"] for r in records), sum(r[0]["fp"] for r in records),
                                      sum(r[0]["fn"] for r in records),
                                      [m[2] for r in records for m in r[3]])})
        views = sorted({r[0]["view"] for r in records})
        for view in views:
            subset = [r for r in records if r[0]["view"] == view]
            by_view.append({"model": name, "backend": backend, "view": view, "images": len(subset),
                "artifacts": len({r[0]["artifact_id"] for r in subset}),
                **metrics(sum(r[0]["tp"] for r in subset), sum(r[0]["fp"] for r in subset),
                          sum(r[0]["fn"] for r in subset), [m[2] for r in subset for m in r[3]]),
                "mean_class_set_jaccard": (None if backend == "sam" else
                    float(np.mean([r[0]["class_set_jaccard"] for r in subset])))})
        for row, _, _, _ in records:
            per_image.append(row)
        for cls, label in class_names.items():
            for view in views:
                tp = fp = fn = 0; ious = []
                for row, gt, pred, matched in records:
                    if row["view"] != view: continue
                    cls_gt = sum(o["class_id"] == cls for o in gt)
                    cls_pred = sum(p["class_id"] == cls for p in pred)
                    cls_tp = sum(gt[gi]["class_id"] == cls and p["class_id"] == cls for gi, p, _ in matched)
                    tp += cls_tp; fn += cls_gt - cls_tp; fp += cls_pred - cls_tp
                    ious.extend(score for gi, p, score in matched if gt[gi]["class_id"] == cls and p["class_id"] == cls)
                if tp + fp + fn:
                    by_class.append({"model": name, "view": view, "class_id": cls, "class_name": label,
                                     **metrics(tp, fp, fn, ious)})
        grouped = defaultdict(list)
        for row, _, _, _ in records:
            grouped[row["artifact_id"]].append(row)
        for artifact, rows in grouped.items():
            if len(rows) < 2: continue
            if backend == "sam":
                consistency.append({"model": name, "artifact_id": artifact,
                                    "views": ";".join(r["view"] for r in rows), "n_views": len(rows),
                                    "pairwise_predicted_class_jaccard": "",
                                    "mean_per_view_class_set_jaccard_to_gt": ""})
                continue
            sets = [set(x for x in r["pred_classes"].split(";") if x) for r in rows]
            pair = [len(a & b) / len(a | b) if a | b else 1.0
                    for i, a in enumerate(sets) for b in sets[i+1:]]
            consistency.append({"model": name, "artifact_id": artifact, "views": ";".join(r["view"] for r in rows),
                                "n_views": len(rows), "pairwise_predicted_class_jaccard": float(np.mean(pair)) if pair else 1.0,
                                "mean_per_view_class_set_jaccard_to_gt": float(np.mean([r["class_set_jaccard"] for r in rows]))})
        del predictor

    def write(filename, rows):
        if rows:
            with (out / filename).open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]), extrasaction="ignore")
                writer.writeheader(); writer.writerows(rows)
    write("summary_by_model.csv", all_summary)
    write("metrics_by_view.csv", by_view)
    write("metrics_by_class_and_view.csv", by_class)
    write("per_image.csv", per_image)
    write("view_consistency.csv", consistency)
    write("model_errors.csv", model_errors)
    config = {"data": str(data_yaml), "split": "test", "test_images": len(images), "confidence": args.conf,
              "mask_iou_threshold": args.mask_iou, "view_grouping": "filename prefix <artifact>_<A-Z>_...",
              "sam_protocol": "SAM receives one ground-truth box per annotated instance; oracle localization, not comparable to end-to-end detection.",
              "skipped_models": model_errors,
              "models": [{"name": n, "backend": b, "checkpoint": str(p)} for n, b, p in models]}
    (out / "run_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    print(f"Resultados guardados en {out}")


if __name__ == "__main__":
    main()

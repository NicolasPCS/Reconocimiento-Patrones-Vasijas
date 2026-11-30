#!/usr/bin/env python3
"""Evalua detectores en test y separa resultados por tamano de caja."""
import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/no_color_crop_vessels_aug/data.yaml"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IOU_THRESHOLDS = np.arange(0.50, 0.951, 0.05)
INFERENCE_FLOOR = 0.001


def resolve_path(data_yaml: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (data_yaml.parent / path).resolve()


def split_dir(data_yaml: Path, config: dict, split: str) -> Path:
    root = Path(config.get("path", data_yaml.parent))
    if not root.is_absolute():
        root = data_yaml.parent / root
    value = config.get(split, config.get("val") if split == "valid" else None)
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def read_objects(label_path: Path) -> list[dict]:
    objects = []
    if not label_path.is_file():
        return objects
    for line in label_path.read_text().splitlines():
        parts = line.split()
        try:
            cls = int(float(parts[0]))
            values = np.asarray([float(v) for v in parts[1:]], dtype=np.float32)
        except (ValueError, IndexError):
            continue
        if len(values) == 4:
            xc, yc, bw, bh = values
            box = [xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2]
        elif len(values) >= 6 and len(values) % 2 == 0:
            points = values.reshape(-1, 2)
            box = [points[:, 0].min(), points[:, 1].min(),
                   points[:, 0].max(), points[:, 1].max()]
        else:
            continue
        x1, y1, x2, y2 = np.clip(box, 0.0, 1.0)
        if x2 <= x1 or y2 <= y1:
            continue
        objects.append({"class_id": cls, "box": [float(x1), float(y1), float(x2), float(y2)],
                        "area": float((x2 - x1) * (y2 - y1))})
    return objects


def image_label_path(image_path: Path, images_dir: Path) -> Path:
    return images_dir.parent / "labels" / image_path.relative_to(images_dir).with_suffix(".txt")


def get_images(directory: Path) -> list[Path]:
    if directory.is_file():
        return [directory]
    return sorted(p for p in directory.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def discover_models() -> list[tuple[str, str, Path]]:
    roots = [
        ("yolo", "train_yolov11_det*"),
        ("rtdetr", "train_rtdetr_det"),
        ("rtdetr", "train_rtdetr_x_det"),
        ("dinov3", "train_dinov3_det"),
    ]
    models = []
    for backend, pattern in roots:
        for weights in sorted((ROOT / "experiments").glob(f"{pattern}/**/best.pt")):
            name = "_".join(weights.relative_to(ROOT / "experiments").parts[:-2])
            models.append((name, backend, weights))
    return models


def parse_model_spec(value: str) -> tuple[str, str, Path]:
    try:
        name, backend, weights = value.split("=", 2)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Usa NAME=BACKEND=CHECKPOINT; BACKEND: yolo|rtdetr|dinov3") from exc
    if backend not in {"yolo", "rtdetr", "dinov3"}:
        raise argparse.ArgumentTypeError(f"Backend no soportado: {backend}")
    path = Path(weights)
    return name, backend, path if path.is_absolute() else (ROOT / path).resolve()


class Detector:
    def __init__(self, backend: str, weights: Path, num_classes: int, device: str):
        self.backend, self.device = backend, device
        if backend in {"yolo", "rtdetr"}:
            if backend == "yolo":
                from ultralytics import YOLO
                self.model = YOLO(str(weights))
            else:
                from ultralytics import RTDETR
                self.model = RTDETR(str(weights))
        else:
            import torch
            from train_dinov3_det import make_model
            torch_device = torch.device("cuda:0" if device == "0" else device)
            checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
            self.model = make_model(num_classes, checkpoint["model_id"],
                                    checkpoint.get("backbone_trainable", False))
            self.model.load_state_dict(checkpoint["model"])
            self.model.to(torch_device).eval()
            self.torch, self.torch_device = torch, torch_device

    def predict(self, image_path: Path, imgsz: int, nms_iou: float) -> list[dict]:
        if self.backend in {"yolo", "rtdetr"}:
            result = self.model.predict(str(image_path), imgsz=imgsz, conf=INFERENCE_FLOOR,
                                        iou=nms_iou, device=self.device, verbose=False,
                                        max_det=300)[0]
            if result.boxes is None:
                return []
            boxes = result.boxes.xyxy.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)
            scores = result.boxes.conf.cpu().numpy()
        else:
            from torchvision.transforms.functional import to_tensor
            with Image.open(image_path) as image:
                tensor = to_tensor(image.convert("RGB")).to(self.torch_device)
                width, height = image.size
            with self.torch.inference_mode():
                result = self.model([tensor])[0]
            boxes = result["boxes"].cpu().numpy()
            classes = result["labels"].cpu().numpy().astype(int) - 1
            scores = result["scores"].cpu().numpy()
        with Image.open(image_path) as image:
            width, height = image.size
        detections = []
        for box, cls, score in zip(boxes, classes, scores):
            x1, y1, x2, y2 = np.clip(box, [0, 0, 0, 0], [width, height, width, height])
            area = max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1)) / (width * height)
            detections.append({"class_id": int(cls), "confidence": float(score),
                               "box": [float(x1 / width), float(y1 / height),
                                       float(x2 / width), float(y2 / height)], "area": area})
        return detections


def in_range(area: float, bounds: tuple[float, float | None, bool] | None) -> bool:
    if bounds is None:
        return True
    low, high, include_low = bounds
    return (area >= low if include_low else area > low) and (high is None or area <= high)


def iou(box: list[float], other: list[float]) -> float:
    x1, y1 = max(box[0], other[0]), max(box[1], other[1])
    x2, y2 = min(box[2], other[2]), min(box[3], other[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    area_b = max(0.0, other[2] - other[0]) * max(0.0, other[3] - other[1])
    return intersection / max(area_a + area_b - intersection, 1e-12)


def average_precision(events: list[int], num_gt: int) -> float | None:
    if num_gt == 0:
        return None
    if not events:
        return 0.0
    values = np.asarray(events, dtype=np.float32)
    tp = np.cumsum(values == 1)
    fp = np.cumsum(values == 0)
    recall = tp / num_gt
    precision = tp / np.maximum(tp + fp, 1)
    return float(np.mean([precision[recall >= r].max() if np.any(recall >= r) else 0.0
                          for r in np.linspace(0, 1, 101)]))


def evaluate_threshold(gt_by_image: list[list[dict]], pred_by_image: list[list[dict]],
                       bounds: tuple[float, float | None, bool] | None,
                       iou_threshold: float, conf_threshold: float | None = None) -> dict:
    classes = sorted({o["class_id"] for row in gt_by_image + pred_by_image for o in row})
    per_class = {}
    for cls in classes:
        gt_indices = {}
        excluded = {}
        num_gt = 0
        for image_id, objects in enumerate(gt_by_image):
            gt_indices[image_id] = [i for i, obj in enumerate(objects)
                                    if obj["class_id"] == cls and in_range(obj["area"], bounds)]
            excluded[image_id] = [obj for obj in objects
                                 if obj["class_id"] == cls and not in_range(obj["area"], bounds)]
            num_gt += len(gt_indices[image_id])
        detections = [(obj["confidence"], image_id, i, obj)
                      for image_id, objects in enumerate(pred_by_image)
                      for i, obj in enumerate(objects)
                      if obj["class_id"] == cls and in_range(obj["area"], bounds)
                      and (conf_threshold is None or obj["confidence"] >= conf_threshold)]
        detections.sort(key=lambda item: item[0], reverse=True)
        matched, events = set(), []
        for _, image_id, _, pred in detections:
            candidates = [(iou(pred["box"], gt_by_image[image_id][gi]["box"]), gi)
                          for gi in gt_indices[image_id] if (image_id, gi) not in matched]
            best_iou, best_gt = max(candidates, default=(0.0, None))
            if best_iou >= iou_threshold:
                matched.add((image_id, best_gt))
                events.append(1)
            elif any(iou(pred["box"], obj["box"]) >= iou_threshold for obj in excluded[image_id]):
                events.append(-1)
            else:
                events.append(0)
        scored_events = [event for event in events if event >= 0]
        tp = sum(event == 1 for event in scored_events)
        fp = sum(event == 0 for event in scored_events)
        fn = num_gt - tp
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        per_class[cls] = {"gt_instances": num_gt, "tp": tp, "fp": fp, "fn": fn,
                          "precision": precision, "recall": recall,
                          "f1": 2 * precision * recall / max(precision + recall, 1e-12),
                          "ap": average_precision(scored_events, num_gt),
                          "images_with_gt": sum(bool(ids) for ids in gt_indices.values())}
    tp = sum(row["tp"] for row in per_class.values())
    fp = sum(row["fp"] for row in per_class.values())
    fn = sum(row["fn"] for row in per_class.values())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-12),
            "gt_instances": sum(row["gt_instances"] for row in per_class.values()),
            "images_with_gt": len({i for i, row in enumerate(gt_by_image)
                                    if any(obj["class_id"] in per_class and in_range(obj["area"], bounds)
                                           for obj in row)}),
            "per_class": per_class}


def evaluate_size(gt_by_image, pred_by_image, bounds, conf_threshold):
    fixed = evaluate_threshold(gt_by_image, pred_by_image, bounds, 0.50, conf_threshold)
    ap_results = [evaluate_threshold(gt_by_image, pred_by_image, bounds, float(th))
                  for th in IOU_THRESHOLDS]
    classes = set(fixed["per_class"])
    class_rows = {}
    for cls in classes:
        row = fixed["per_class"][cls].copy()
        row["ap50"] = ap_results[0]["per_class"].get(cls, {}).get("ap")
        aps = [result["per_class"].get(cls, {}).get("ap") for result in ap_results]
        valid_aps = [value for value in aps if value is not None]
        row["map50_95"] = float(np.mean(valid_aps)) if valid_aps else None
        class_rows[cls] = row
    all_aps = [row["ap50"] for row in class_rows.values() if row["ap50"] is not None]
    all_map = [row["map50_95"] for row in class_rows.values() if row["map50_95"] is not None]
    return {**{k: v for k, v in fixed.items() if k != "per_class"},
            "map50": float(np.mean(all_aps)) if all_aps else 0.0,
            "map50_95": float(np.mean(all_map)) if all_map else 0.0}, class_rows


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", action="append", type=parse_model_spec,
                        help="NAME=BACKEND=CHECKPOINT; admite repeticion, backend: yolo|rtdetr|dinov3")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.7)
    parser.add_argument("--device", default="0")
    parser.add_argument("--max-images", type=int, default=0, help="Limite opcional para prueba rapida")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    data_yaml = args.data.resolve()
    config = yaml.safe_load(data_yaml.read_text())
    names = config["names"]
    class_names = {int(k): str(v) for k, v in names.items()} if isinstance(names, dict) else dict(enumerate(names))
    train_dir, test_dir = split_dir(data_yaml, config, "train"), split_dir(data_yaml, config, "test")
    test_images = get_images(test_dir)
    if args.max_images:
        test_images = test_images[:args.max_images]
    if not test_images:
        raise FileNotFoundError(f"No hay imagenes de test en {test_dir}")

    train_areas = [obj["area"] for label in (train_dir.parent / "labels").rglob("*.txt")
                   for obj in read_objects(label)]
    if not train_areas:
        raise RuntimeError("No se encontraron cajas validas en las anotaciones train")
    q1, q2 = (float(v) for v in np.quantile(train_areas, [1 / 3, 2 / 3]))
    bins = [("small", (0.0, q1, True)), ("medium", (q1, q2, False)),
            ("large", (q2, None, False)), ("all", None)]
    print(f"Cortes de area relativa estimados solo en train: small <= {q1:.5f}; "
          f"medium <= {q2:.5f}; large > {q2:.5f}", flush=True)

    gt_by_image, image_sizes = [], []
    for image_path in test_images:
        with Image.open(image_path) as image:
            width, height = image.size
        label_path = image_label_path(image_path, test_dir)
        gt_by_image.append(read_objects(label_path))
        image_sizes.append((width, height))

    models = args.model or discover_models()
    if not models:
        raise FileNotFoundError("No encontre checkpoints best.pt; pasa --model NAME=BACKEND=CHECKPOINT")
    out_dir = args.output_dir or ROOT / "experiments/evaluate_detectors_by_size" / datetime.now().strftime("%Y%m%d_%H%M%S")
    if not out_dir.is_absolute():
        out_dir = (ROOT / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows, class_rows, prediction_rows = [], [], []
    for name, backend, weights in models:
        if not weights.is_file():
            raise FileNotFoundError(f"No existe checkpoint: {weights}")
        print(f"Evaluando {name} ({backend})", flush=True)
        detector = Detector(backend, weights, len(class_names), args.device)
        pred_by_image = []
        for index, image_path in enumerate(test_images, 1):
            predictions = detector.predict(image_path, args.imgsz, args.nms_iou)
            pred_by_image.append(predictions)
            width, height = image_sizes[index - 1]
            for pred in predictions:
                prediction_rows.append({"model": name, "image": str(image_path),
                                       "class_id": pred["class_id"],
                                       "class_name": class_names.get(pred["class_id"], "unknown"),
                                       "confidence": pred["confidence"], "area_fraction": pred["area"],
                                       "x1": pred["box"][0] * width, "y1": pred["box"][1] * height,
                                       "x2": pred["box"][2] * width, "y2": pred["box"][3] * height})
            if index % 10 == 0 or index == len(test_images):
                print(f"  test {index}/{len(test_images)}", flush=True)
        del detector

        for bin_name, bounds in bins:
            metrics, per_class = evaluate_size(gt_by_image, pred_by_image, bounds, args.conf)
            summary_rows.append({"model": name, "backend": backend, "size_bin": bin_name,
                                 "area_low": bounds[0] if bounds else "", "area_high": bounds[1] if bounds else "",
                                 "images_test": len(test_images), **metrics, "conf_threshold": args.conf,
                                 "iou_threshold": 0.50})
            for cls, row in per_class.items():
                class_rows.append({"model": name, "size_bin": bin_name, "class_id": cls,
                                   "class_name": class_names.get(cls, "unknown"), **row})

    write_csv(out_dir / "metrics_by_size.csv", summary_rows,
              ["model", "backend", "size_bin", "area_low", "area_high", "images_test",
               "images_with_gt", "gt_instances", "tp", "fp", "fn", "precision", "recall", "f1",
               "map50", "map50_95", "conf_threshold", "iou_threshold"])
    write_csv(out_dir / "per_class_by_size.csv", class_rows,
              ["model", "size_bin", "class_id", "class_name", "images_with_gt", "gt_instances",
               "tp", "fp", "fn", "precision", "recall", "f1", "ap50", "map50_95"])
    write_csv(out_dir / "predictions.csv", prediction_rows,
              ["model", "image", "class_id", "class_name", "confidence", "area_fraction",
               "x1", "y1", "x2", "y2"])
    run_config = {"data": str(data_yaml), "test_images": len(test_images), "imgsz": args.imgsz,
                  "confidence_threshold": args.conf, "inference_confidence_floor": INFERENCE_FLOOR,
                  "nms_iou": args.nms_iou, "size_bins_from_train_area_quantiles": {"q33": q1, "q66": q2},
                  "models": [{"name": n, "backend": b, "weights": str(w)} for n, b, w in models]}
    (out_dir / "run_config.yaml").write_text(yaml.safe_dump(run_config, sort_keys=False, allow_unicode=True))
    print(f"Resultados guardados en: {out_dir}")


if __name__ == "__main__":
    main()

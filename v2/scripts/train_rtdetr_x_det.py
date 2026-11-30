from pathlib import Path
from datetime import datetime
import argparse

import numpy as np
import yaml
from ultralytics import RTDETR


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / "data" / "no_color_crop_vessels_aug" / "data.yaml"
MODEL_SIZE = "rtdetr-x.pt"
SEED = 42


def to_serializable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]
    return obj


def polygon_or_box_to_box(parts):
    class_id = int(float(parts[0]))
    values = np.asarray([float(v) for v in parts[1:]], dtype=np.float32)
    if len(values) == 4:
        xc, yc, width, height = values
    elif len(values) >= 6 and len(values) % 2 == 0:
        points = values.reshape(-1, 2)
        x_min, y_min = points.min(axis=0)
        x_max, y_max = points.max(axis=0)
        xc, yc = (x_min + x_max) / 2, (y_min + y_max) / 2
        width, height = x_max - x_min, y_max - y_min
    else:
        return None
    xc, yc = np.clip([xc, yc], 0, 1)
    width, height = np.clip([width, height], 0, 1)
    if width <= 0 or height <= 0:
        return None
    return class_id, xc, yc, width, height


def convert_label_file(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if source.is_file():
        for line in source.read_text().splitlines():
            parts = line.split()
            if not parts:
                continue
            box = polygon_or_box_to_box(parts)
            if box is not None:
                rows.append("{} {:.6f} {:.6f} {:.6f} {:.6f}".format(*box))
    target.write_text("\n".join(rows) + ("\n" if rows else ""))


def source_path(data_yaml, value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (data_yaml.parent / path).resolve()


def prepare_detection_dataset(data_yaml, output):
    config = yaml.safe_load(data_yaml.read_text())
    output.mkdir(parents=True)
    split_keys = (("train", "train"), ("val", "valid"), ("test", "test"))
    for key, split in split_keys:
        source_images = source_path(data_yaml, config.get(key, config.get("valid") if key == "val" else ""))
        source_labels = source_images.parent / "labels"
        target_images = output / split / "images"
        target_labels = output / split / "labels"
        target_images.parent.mkdir(parents=True, exist_ok=True)
        target_images.symlink_to(source_images, target_is_directory=True)
        target_labels.mkdir(parents=True, exist_ok=True)
        for label in sorted(source_labels.rglob("*.txt")):
            convert_label_file(label, target_labels / label.relative_to(source_labels))

    detection_yaml = {
        "train": str(output / "train" / "images"),
        "val": str(output / "valid" / "images"),
        "test": str(output / "test" / "images"),
        "nc": int(config.get("nc", len(config["names"]))),
        "names": config["names"],
    }
    yaml_path = output / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(detection_yaml, sort_keys=False, allow_unicode=True))
    return yaml_path


def main():
    parser = argparse.ArgumentParser(description="Entrena RT-DETR-X para deteccion de patrones.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=2, help="RT-DETR-X requiere mas memoria; ajusta segun la GPU.")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    run = PROJECT_ROOT / "experiments" / "train_rtdetr_x_det" / datetime.now().strftime("%Y%m%d_%H%M%S")
    detection_yaml = prepare_detection_dataset(args.data.resolve(), run / "detection_dataset")
    export_dir = run / "exports"
    export_dir.mkdir(parents=True)

    model = RTDETR(MODEL_SIZE)
    model.train(data=str(detection_yaml), task="detect", epochs=args.epochs,
                patience=args.patience, imgsz=args.imgsz, batch=args.batch,
                device=args.device, seed=SEED, project=str(run.parent), name=run.name,
                exist_ok=True)
    metrics = model.val(data=str(detection_yaml), imgsz=args.imgsz, split="test",
                        device=args.device, project=str(run), name="test_metrics", exist_ok=True)
    report = {"model": MODEL_SIZE, "task": "detect", "data": str(detection_yaml),
              "split": "test", "imgsz": args.imgsz,
              "metrics": to_serializable(metrics.results_dict)}
    metrics_path = export_dir / "test_metrics.yaml"
    metrics_path.write_text(yaml.safe_dump(report, sort_keys=False, allow_unicode=True))
    print(f"Metricas guardadas en: {metrics_path}")


if __name__ == "__main__":
    main()

from pathlib import Path
from datetime import datetime
import shutil
import yaml

import numpy as np
from ultralytics import RTDETR


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DATA_ROOT = PROJECT_ROOT / "data" / "no_color_crop_vessels_aug"
SOURCE_DATA_YAML = SOURCE_DATA_ROOT / "data.yaml"

MODEL_SIZE = "rtdetr-l.pt"
RUN_DIR = PROJECT_ROOT / "experiments" / "train_rtdetr_det" / datetime.now().strftime("%Y%m%d_%H%M%S")
DETECTION_DATA_ROOT = RUN_DIR / "detection_dataset"
DATA_YAML = DETECTION_DATA_ROOT / "data.yaml"
EXPORT_DIR = RUN_DIR / "exports"

EPOCHS = 500  # Máximo; Ultralytics detiene si no mejora la validación.
PATIENCE = 50
IMGSZ = 640
BATCH = 4
SEED = 42


def to_serializable(obj):
    """Convierte tensores, arrays y objetos NumPy a tipos compatibles con YAML."""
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
    values = np.array([float(v) for v in parts[1:]], dtype=np.float32)

    if len(values) == 4:
        xc, yc, width, height = values
    elif len(values) >= 6 and len(values) % 2 == 0:
        points = values.reshape(-1, 2)
        x_min, y_min = points.min(axis=0)
        x_max, y_max = points.max(axis=0)
        xc = (x_min + x_max) / 2.0
        yc = (y_min + y_max) / 2.0
        width = x_max - x_min
        height = y_max - y_min
    else:
        return None

    xc = float(np.clip(xc, 0.0, 1.0))
    yc = float(np.clip(yc, 0.0, 1.0))
    width = float(np.clip(width, 0.0, 1.0))
    height = float(np.clip(height, 0.0, 1.0))
    if width <= 0.0 or height <= 0.0:
        return None

    return class_id, xc, yc, width, height


def convert_label_file(source_label: Path, target_label: Path):
    target_label.parent.mkdir(parents=True, exist_ok=True)
    converted_lines = []

    if source_label.exists():
        with source_label.open("r") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                box = polygon_or_box_to_box(parts)
                if box is None:
                    continue
                class_id, xc, yc, width, height = box
                converted_lines.append(f"{class_id} {xc:.6f} {yc:.6f} {width:.6f} {height:.6f}")

    with target_label.open("w") as f:
        if converted_lines:
            f.write("\n".join(converted_lines) + "\n")


def link_images_dir(source_images: Path, target_images: Path):
    target_images.parent.mkdir(parents=True, exist_ok=True)
    if target_images.exists() or target_images.is_symlink():
        if target_images.is_symlink() and target_images.resolve() == source_images.resolve():
            return
        if target_images.is_dir() and not target_images.is_symlink():
            return
        target_images.unlink()
    target_images.symlink_to(source_images, target_is_directory=True)


def prepare_detection_dataset():
    if not SOURCE_DATA_ROOT.exists():
        raise FileNotFoundError(f"No existe el dataset fuente: {SOURCE_DATA_ROOT}")
    with SOURCE_DATA_YAML.open("r") as f:
        source_cfg = yaml.safe_load(f)

    for split in ["train", "valid", "test"]:
        source_images = SOURCE_DATA_ROOT / split / "images"
        source_labels = SOURCE_DATA_ROOT / split / "labels"
        target_images = DETECTION_DATA_ROOT / split / "images"
        target_labels = DETECTION_DATA_ROOT / split / "labels"

        if not source_images.is_dir():
            raise FileNotFoundError(f"No existe la carpeta de imagenes: {source_images}")
        if not source_labels.is_dir():
            raise FileNotFoundError(f"No existe la carpeta de labels: {source_labels}")

        link_images_dir(source_images, target_images)
        target_labels.mkdir(parents=True, exist_ok=True)

        for source_label in sorted(source_labels.rglob("*.txt")):
            convert_label_file(source_label, target_labels / source_label.relative_to(source_labels))

    data_yaml = {
        "train": str(DETECTION_DATA_ROOT / "train" / "images"),
        "val": str(DETECTION_DATA_ROOT / "valid" / "images"),
        "test": str(DETECTION_DATA_ROOT / "test" / "images"),
        "nc": int(source_cfg.get("nc", len(source_cfg["names"]))),
        "names": source_cfg["names"],
    }
    DETECTION_DATA_ROOT.mkdir(parents=True, exist_ok=True)
    with DATA_YAML.open("w") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    print(f"Dataset de deteccion preparado en: {DETECTION_DATA_ROOT}")
    print(f"data.yaml: {DATA_YAML}")


def main():
    prepare_detection_dataset()
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    model = RTDETR(MODEL_SIZE)
    model.train(
        data=str(DATA_YAML),
        task="detect",
        epochs=EPOCHS,
        patience=PATIENCE,
        imgsz=IMGSZ,
        batch=BATCH,
        seed=SEED,
        project=str(RUN_DIR.parent),
        name=RUN_DIR.name,
        exist_ok=True,
    )

    metrics = model.val(
        data=str(DATA_YAML),
        imgsz=IMGSZ,
        split="test",
        project=str(RUN_DIR),
        name="test_metrics",
        exist_ok=True,
    )
    print(metrics)

    metrics_yaml = {
        "model": MODEL_SIZE,
        "task": "detect",
        "data": str(DATA_YAML),
        "split": "test",
        "imgsz": IMGSZ,
        "metrics": to_serializable(metrics.results_dict),
    }

    metrics_path = EXPORT_DIR / "test_metrics.yaml"
    with metrics_path.open("w") as f:
        yaml.safe_dump(metrics_yaml, f, sort_keys=False, allow_unicode=True)

    print(f"Metricas guardadas en: {metrics_path}")


if __name__ == "__main__":
    main()

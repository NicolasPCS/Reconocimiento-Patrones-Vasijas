from ultralytics import YOLO
import numpy as np
import yaml
from pathlib import Path

def to_serializable(obj):
    """
    Convierte tensores, arrays y objetos NumPy a tipos compatibles con YAML.
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()

    if isinstance(obj, np.generic):
        return obj.item()

    if isinstance(obj, dict):
        return {str(k): to_serializable(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]

    return obj

PROJECT_ROOT = Path("/home/isipiran/Reconocimiento-Patrones-Vasijas")
DATA_YAML = Path("/home/isipiran/Reconocimiento-Patrones-Vasijas/data/yolov11_15classes/data.yaml")
MODEL_SIZE = "yolo11s-seg.pt"
RUN_DIR = PROJECT_ROOT / "runs" / "segment" / "yolo11s_15classes"
EXPORT_DIR = RUN_DIR / "exports"

EXPORT_DIR.mkdir(parents=True, exist_ok=True)

model = YOLO(MODEL_SIZE)

EPOCHS = 100
IMGSZ = 312
BATCH = 8
SEED = 0

results = model.train(
    data=str(DATA_YAML),
    task="segment",
    epochs=EPOCHS,
    imgsz=IMGSZ,
    batch=BATCH,
    seed=SEED,
    project=str(RUN_DIR.parent),
    name=RUN_DIR.name,
    exist_ok=True,
)

metrics = model.val(data=str(DATA_YAML), imgsz=IMGSZ, split="test", project=str(RUN_DIR), name="test_metrics", exist_ok=True)

print(metrics)

metrics_dict = metrics.results_dict

metrics_yaml = {
    "data": str(DATA_YAML),
    "split": "test",
    "imgsz": 1280,
    "metrics": to_serializable(metrics_dict)
}

metrics_path = EXPORT_DIR / "test_metrics.yaml"

with open(metrics_path, "w") as f:
    yaml.safe_dump(metrics_yaml, f, sort_keys=False, allow_unicode=True)

print(f"Métricas guardadas en: {metrics_path}")
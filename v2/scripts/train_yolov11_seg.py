import argparse
from ultralytics import YOLO
import numpy as np
import yaml
from pathlib import Path
from datetime import datetime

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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = PROJECT_ROOT / "data" / "no_color_crop_vessels_aug" / "data.yaml"
MODEL_SIZE = "yolo11s-seg.pt"

def main():
    parser = argparse.ArgumentParser(description="Entrena YOLO11-seg con etiquetas YOLO de instancia.")
    parser.add_argument("--data", type=Path, default=DATA_YAML)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    data_yaml = args.data.resolve()
    if not data_yaml.is_file():
        raise FileNotFoundError(f"No existe data.yaml: {data_yaml}")
    run_dir = PROJECT_ROOT / "experiments" / "train_yolov11_seg" / datetime.now().strftime("%Y%m%d_%H%M%S")
    export_dir = run_dir / "exports"
    run_dir.mkdir(parents=True, exist_ok=False)
    dataset_cfg = yaml.safe_load(data_yaml.read_text())
    dataset_root = Path(dataset_cfg.get("path", data_yaml.parent))
    if not dataset_root.is_absolute():
        dataset_root = data_yaml.parent / dataset_root
    dataset_cfg["path"] = str(dataset_root.resolve())
    run_data_yaml = run_dir / "data.yaml"
    run_data_yaml.write_text(yaml.safe_dump(dataset_cfg, sort_keys=False, allow_unicode=True))

    model = YOLO(MODEL_SIZE)
    model.train(data=str(run_data_yaml), task="segment", epochs=args.epochs, imgsz=args.imgsz,
                batch=args.batch, device=args.device, seed=42, patience=30, pretrained=True,
                project=str(run_dir), name="train", exist_ok=False)
    best_model = YOLO(str(run_dir / "train" / "weights" / "best.pt"))
    metrics = best_model.val(data=str(run_data_yaml), imgsz=args.imgsz, split="test", device=args.device,
                             project=str(run_dir), name="test", exist_ok=False)
    print(metrics)
    export_dir.mkdir(parents=True, exist_ok=True)
    metrics_yaml = {"model": MODEL_SIZE, "task": "segment", "data": str(run_data_yaml),
                    "source_data": str(data_yaml),
                    "split": "test", "imgsz": args.imgsz,
                    "metrics": to_serializable(metrics.results_dict)}
    metrics_path = export_dir / "test_metrics.yaml"
    with metrics_path.open("w") as f:
        yaml.safe_dump(metrics_yaml, f, sort_keys=False, allow_unicode=True)
    print(f"Metricas guardadas en: {metrics_path}")

if __name__ == "__main__":
    main()

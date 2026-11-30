#!/usr/bin/env python3
"""Fine-tunea RF-DETR para segmentacion de instancias desde un dataset YOLO-seg."""
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from rfdetr import RFDETRSegMedium, RFDETRSegSmall


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "no_color_crop_vessels_aug" / "data.yaml"


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(v) for v in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--variant", choices=("small", "medium"), default="small")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()
    data_yaml = args.data.resolve()
    if not data_yaml.is_file():
        raise FileNotFoundError(f"No existe data.yaml: {data_yaml}")

    run = ROOT / "experiments" / "train_rfdetr_seg" / datetime.now().strftime("%Y%m%d_%H%M%S")
    run.mkdir(parents=True, exist_ok=False)
    model = (RFDETRSegSmall if args.variant == "small" else RFDETRSegMedium)()
    model.train(
        dataset_dir=str(data_yaml.parent),
        epochs=args.epochs,
        batch_size=args.batch,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.lr,
        output_dir=str(run),
        early_stopping=True,
        early_stopping_patience=args.patience,
        seed=42,
        run_test=False,
    )
    metrics = model.evaluate(dataset_dir=str(data_yaml.parent), split="test")
    report = {
        "model": f"RF-DETR-Seg-{args.variant}",
        "data": str(data_yaml),
        "split": "test",
        "epochs_max": args.epochs,
        "batch": args.batch,
        "grad_accum_steps": args.grad_accum_steps,
        "learning_rate": args.lr,
        "metrics": serializable(metrics),
    }
    metrics_path = run / "test_metrics.yaml"
    metrics_path.write_text(yaml.safe_dump(report, sort_keys=False, allow_unicode=True))
    print(f"Metricas guardadas en: {metrics_path}")


if __name__ == "__main__":
    main()

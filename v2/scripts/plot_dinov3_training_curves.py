#!/usr/bin/env python3
"""Grafica las metricas por epoca guardadas por train_dinov3_det.py."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "experiments" / "train_dinov3_det"
SERIES = (
    ("train_loss", "train/loss", "Loss de entrenamiento"),
    ("valid_precision", "valid/precision", "Precision en validacion"),
    ("valid_recall", "valid/recall", "Recall en validacion"),
    ("valid_f1", "valid/F1", "F1 en validacion"),
)


def locate_metrics(path: Path) -> Path:
    if path.is_file():
        return path
    direct = path / "metrics.yaml"
    if direct.is_file():
        return direct
    runs = sorted(path.glob("*/metrics.yaml"))
    if not runs:
        raise FileNotFoundError(f"No encontre metrics.yaml en: {path}")
    return runs[-1]


def smooth(values: np.ndarray, window: int) -> np.ndarray:
    window = min(max(window, 1), len(values))
    padding = window // 2
    padded = np.pad(values, (padding, window - 1 - padding), mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path, default=DEFAULT_RUN,
                        help="Carpeta de ejecucion o raiz experiments/train_dinov3_det")
    parser.add_argument("--window", type=int, default=11, help="Ventana de suavizado")
    parser.add_argument("--output", type=Path, help="Ruta PNG opcional")
    args = parser.parse_args()

    metrics_path = locate_metrics(args.run.resolve())
    report = yaml.safe_load(metrics_path.read_text())
    history = report.get("history", [])
    if not history:
        raise ValueError(f"No hay historial por epoca en {metrics_path}")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=150)
    for ax, (field, label, title) in zip(axes.flat, SERIES):
        rows = [row for row in history if field in row]
        epochs = np.asarray([row["epoch"] for row in rows], dtype=int)
        values = np.asarray([row[field] for row in rows], dtype=float)
        ax.plot(epochs, values, "o-", color="#2878B5", markersize=3, linewidth=1.2, label="resultados")
        ax.plot(epochs, smooth(values, args.window), "--", color="#F28E2B", linewidth=2, label="suavizado")
        ax.set_title(title)
        ax.set_xlabel("Epoca")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.25)
        ax.legend()
        if field != "train_loss":
            ax.set_ylim(0, 1)

    test = report.get("test_class_aware_box_metrics_iou50", {})
    test_text = ""
    if test:
        test_text = (f" | Test bbox IoU 0.50: P={test.get('precision', float('nan')):.3f}, "
                     f"R={test.get('recall', float('nan')):.3f}, F1={test.get('f1', float('nan')):.3f}")
    fig.suptitle(f"{report.get('model', 'DINOv3')} | {len(history)} epocas{test_text}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    output = args.output.resolve() if args.output else metrics_path.parent / "training_curves.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    print(f"Grafico guardado en: {output}")


if __name__ == "__main__":
    main()

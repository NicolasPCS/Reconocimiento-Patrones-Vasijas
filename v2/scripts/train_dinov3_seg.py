#!/usr/bin/env python3
"""Entrena segmentacion de instancias con backbone DINOv3 y cabeza Mask R-CNN."""
import argparse
import math
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign
from transformers import AutoModel

from train_maskrcnn_seg import (
    YoloSegInstanceDataset,
    collate_fn,
    evaluate_simple,
    move_targets_to_device,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "no_color_crop_vessels_aug" / "data.yaml"
DEFAULT_MODEL = "facebook/dinov3-vitb16-pretrain-lvd1689m"


class DinoV3Backbone(torch.nn.Module):
    def __init__(self, model_id: str, trainable: bool):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_id)
        config = self.encoder.config
        self.channels = int(config.hidden_size)
        patch = config.patch_size
        self.patch_size = int(patch[0] if isinstance(patch, (tuple, list)) else patch)
        self.prefix_tokens = 1 + int(getattr(config, "num_register_tokens", 0))
        self.out_channels = self.channels
        self.trainable = trainable
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(trainable)
        if not trainable:
            self.encoder.eval()

    def train(self, mode=True):
        super().train(mode)
        if not self.trainable:
            self.encoder.eval()
        return self

    def forward(self, images):
        _, _, height, width = images.shape
        if height % self.patch_size or width % self.patch_size:
            raise ValueError(f"La entrada debe ser divisible por patch_size={self.patch_size}")
        features = self.encoder(pixel_values=images, return_dict=True).last_hidden_state
        features = features[:, self.prefix_tokens:].transpose(1, 2)
        features = features.reshape(images.shape[0], self.channels,
                                    height // self.patch_size, width // self.patch_size)
        return {"0": features}


def build_model(num_classes: int, model_id: str, trainable: bool, min_size: int):
    backbone = DinoV3Backbone(model_id, trainable)
    anchors = AnchorGenerator(sizes=((16, 32, 64, 128, 256),),
                              aspect_ratios=((0.5, 1.0, 2.0),))
    box_pool = MultiScaleRoIAlign(featmap_names=["0"], output_size=7, sampling_ratio=2)
    mask_pool = MultiScaleRoIAlign(featmap_names=["0"], output_size=14, sampling_ratio=2)
    return MaskRCNN(
        backbone,
        num_classes=num_classes + 1,
        min_size=min_size,
        max_size=min_size,
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
        rpn_anchor_generator=anchors,
        box_roi_pool=box_pool,
        mask_roi_pool=mask_pool,
    )


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--min-size", type=int, default=384)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backbone-trainable", action="store_true")
    args = parser.parse_args()
    data_yaml = args.data.resolve()
    if not data_yaml.is_file():
        raise FileNotFoundError(f"No existe data.yaml: {data_yaml}")

    seed_everything(args.seed)
    config = yaml.safe_load(data_yaml.read_text())
    num_classes = int(config.get("nc", len(config["names"])))
    train_set = YoloSegInstanceDataset(data_yaml, "train")
    valid_set = YoloSegInstanceDataset(data_yaml, "valid")
    test_set = YoloSegInstanceDataset(data_yaml, "test")
    print(f"Dataset: train={len(train_set)}, valid={len(valid_set)}, test={len(test_set)}", flush=True)
    loader_args = {"num_workers": args.workers, "collate_fn": collate_fn,
                   "pin_memory": torch.cuda.is_available()}
    train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True, **loader_args)
    valid_loader = DataLoader(valid_set, batch_size=1, shuffle=False, **loader_args)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, **loader_args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Construyendo modelo en {device}; batch={args.batch}, workers={args.workers}, size={args.min_size}", flush=True)
    model = build_model(num_classes, args.model_id, args.backbone_trainable, args.min_size).to(device)
    print("Modelo listo; iniciando entrenamiento", flush=True)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.lr, weight_decay=1e-4)
    run = ROOT / "experiments" / "train_dinov3_seg" / datetime.now().strftime("%Y%m%d_%H%M%S")
    weights_dir = run / "weights"
    weights_dir.mkdir(parents=True, exist_ok=False)
    best_f1, stale, history = -math.inf, 0, []

    for epoch in range(1, args.epochs + 1):
        model.train()
        start, losses = time.time(), []
        for images, targets in tqdm(train_loader, desc=f"Train {epoch}/{args.epochs}", leave=False):
            images = [image.to(device) for image in images]
            targets = move_targets_to_device(targets, device)
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        print(f"Epoch {epoch}: validando...", flush=True)
        valid_metrics = evaluate_simple(model, valid_loader, device, num_classes)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "valid_precision": valid_metrics["precision"],
            "valid_recall": valid_metrics["recall"],
            "valid_f1": valid_metrics["f1"],
            "valid_mean_mask_iou": valid_metrics["mean_matched_mask_iou"],
            "elapsed_min": (time.time() - start) / 60,
        }
        history.append(row)
        print(row)
        state = {"model": model.state_dict(), "epoch": epoch, "model_id": args.model_id,
                 "data": str(data_yaml), "backbone_trainable": args.backbone_trainable}
        torch.save(state, weights_dir / "last.pt")
        if row["valid_f1"] > best_f1:
            best_f1, stale = row["valid_f1"], 0
            torch.save(state, weights_dir / "best.pt")
        else:
            stale += 1
        if stale >= args.patience:
            print(f"Early stopping en epoch {epoch}; mejor F1 valid={best_f1:.4f}")
            break

    best = torch.load(weights_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(best["model"])
    print("Evaluando split test...", flush=True)
    test_metrics = evaluate_simple(model, test_loader, device, num_classes)
    report = {
        "model": "MaskRCNN with DINOv3 backbone",
        "model_id": args.model_id,
        "backbone_trainable": args.backbone_trainable,
        "data": str(data_yaml),
        "classes": config["names"],
        "epochs_max": args.epochs,
        "epochs_completed": len(history),
        "batch": args.batch,
        "min_size": args.min_size,
        "test_metrics_mask_iou_threshold_0.5": test_metrics,
        "history": history,
    }
    metrics_path = run / "test_metrics.yaml"
    metrics_path.write_text(yaml.safe_dump(report, sort_keys=False, allow_unicode=True))
    print(f"Metricas guardadas en: {metrics_path}")


if __name__ == "__main__":
    main()

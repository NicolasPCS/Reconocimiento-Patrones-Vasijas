#!/usr/bin/env python3
"""Entrena Faster R-CNN con backbone DINOv3 sobre etiquetas YOLO det/seg."""
import argparse
import csv
import math
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign, box_iou
from torchvision.transforms.functional import to_tensor
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "data/no_color_crop_vessels_aug/data.yaml"
MODEL_ID = "facebook/dinov3-vitb16-pretrain-lvd1689m"


def image_dir(cfg_path, cfg, split):
    value = cfg["val"] if split == "valid" else cfg[split]
    path = Path(value)
    return path.resolve() if path.is_absolute() else (cfg_path.parent / path).resolve()


def label_path(image):
    return image.parent.parent / "labels" / f"{image.stem}.txt"


class YoloDetectionDataset(Dataset):
    def __init__(self, cfg_path, split):
        self.cfg = yaml.safe_load(cfg_path.read_text())
        self.images = sorted(p for p in image_dir(cfg_path, self.cfg, split).rglob("*")
                             if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
        self.nc = int(self.cfg.get("nc", len(self.cfg["names"])))
        if not self.images:
            raise RuntimeError(f"No hay imágenes del split {split}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        path = self.images[idx]
        image = Image.open(path).convert("RGB")
        w, h = image.size
        boxes, labels = [], []
        lp = label_path(path)
        if lp.is_file():
            for line in lp.read_text().splitlines():
                parts = line.split()
                try:
                    cls = int(float(parts[0]))
                    values = np.asarray([float(v) for v in parts[1:]], dtype=np.float32)
                except (ValueError, IndexError):
                    continue
                if len(values) == 4:
                    xc, yc, bw, bh = values
                    x1, y1, x2, y2 = (xc-bw/2)*w, (yc-bh/2)*h, (xc+bw/2)*w, (yc+bh/2)*h
                elif len(values) >= 6 and len(values) % 2 == 0:
                    points = values.reshape(-1, 2) * [w, h]
                    x1, y1 = points.min(axis=0)
                    x2, y2 = points.max(axis=0)
                else:
                    continue
                if 0 <= cls < self.nc and x2 > x1 and y2 > y1:
                    boxes.append([x1, y1, x2, y2]); labels.append(cls + 1)
        target = {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                  "labels": torch.tensor(labels, dtype=torch.int64), "image_id": torch.tensor(idx)}
        return to_tensor(image), target


class DinoV3Backbone(torch.nn.Module):
    def __init__(self, model_id, trainable=False):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_id)
        self.channels = int(self.encoder.config.hidden_size)
        patch = self.encoder.config.patch_size
        self.patch_size = int(patch[0] if isinstance(patch, (tuple, list)) else patch)
        self.prefix_tokens = 1 + int(getattr(self.encoder.config, "num_register_tokens", 0))
        self.out_channels = self.channels
        self.trainable = trainable
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(trainable)

    def train(self, mode=True):
        super().train(mode)
        if not self.trainable:
            self.encoder.eval()
        return self

    def forward(self, images):
        h, w = images.shape[-2:]
        if h % self.patch_size or w % self.patch_size:
            raise ValueError("El tamaño interno de Faster R-CNN debe ser divisible por patch_size")
        features = self.encoder(pixel_values=images, return_dict=True).last_hidden_state[:, self.prefix_tokens:]
        features = features.transpose(1, 2).reshape(images.shape[0], self.channels,
                                                     h // self.patch_size, w // self.patch_size)
        return {"0": features}


def make_model(nc, model_id, trainable):
    backbone = DinoV3Backbone(model_id, trainable)
    anchors = AnchorGenerator(sizes=((32, 64, 128, 256, 512),), aspect_ratios=((0.5, 1.0, 2.0),))
    pool = MultiScaleRoIAlign(featmap_names=["0"], output_size=7, sampling_ratio=2)
    return FasterRCNN(backbone, num_classes=nc + 1, rpn_anchor_generator=anchors,
                      box_roi_pool=pool, min_size=640, max_size=1024,
                      image_mean=[0.485, 0.456, 0.406], image_std=[0.229, 0.224, 0.225])


def collate(batch):
    return tuple(zip(*batch))


@torch.no_grad()
def evaluate(model, loader, device, threshold=0.25, match_iou=0.5):
    model.eval(); tp = fp = fn = 0
    for images, targets in loader:
        outputs = model([im.to(device) for im in images])
        for pred, target in zip(outputs, targets):
            gt_boxes, gt_labels = target["boxes"], target["labels"]
            keep = pred["scores"].cpu() >= threshold
            boxes, labels, scores = pred["boxes"].cpu()[keep], pred["labels"].cpu()[keep], pred["scores"].cpu()[keep]
            matched = set()
            for pi in torch.argsort(scores, descending=True).tolist():
                candidates = [gi for gi, cls in enumerate(gt_labels) if gi not in matched and int(cls) == int(labels[pi])]
                if candidates:
                    ious = box_iou(boxes[pi:pi+1], gt_boxes[candidates])[0]
                    value, at = ious.max(dim=0)
                    if float(value) >= match_iou:
                        tp += 1; matched.add(candidates[int(at)])
                    else:
                        fp += 1
                else:
                    fp += 1
            fn += len(gt_labels) - len(matched)
    precision = tp / max(tp + fp, 1); recall = tp / max(tp + fn, 1)
    return {"precision": precision, "recall": recall,
            "f1": 2*precision*recall/max(precision+recall, 1e-12), "tp": tp, "fp": fp, "fn": fn}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DATA_YAML)
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--patience", type=int, default=35)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--backbone-trainable", action="store_true")
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = ROOT / "experiments/train_dinov3_det" / datetime.now().strftime("%Y%m%d_%H%M%S")
    run.mkdir(parents=True)
    cfg = yaml.safe_load(args.data.read_text())
    train = YoloDetectionDataset(args.data, "train"); valid = YoloDetectionDataset(args.data, "valid")
    test = YoloDetectionDataset(args.data, "test")
    train_loader = DataLoader(train, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                              collate_fn=collate, pin_memory=device.type == "cuda")
    valid_loader = DataLoader(valid, batch_size=1, shuffle=False, num_workers=args.workers, collate_fn=collate)
    test_loader = DataLoader(test, batch_size=1, shuffle=False, num_workers=args.workers, collate_fn=collate)
    model = make_model(train.nc, args.model_id, args.backbone_trainable).to(device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=1e-4)
    best, stale, history = -math.inf, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train(); start = time.time(); losses = []
        for images, targets in train_loader:
            images = [x.to(device) for x in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(images, targets); loss = sum(loss_dict.values())
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            losses.append(float(loss.detach().cpu()))
        metrics = evaluate(model, valid_loader, device)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "valid_f1": metrics["f1"],
               "valid_precision": metrics["precision"], "valid_recall": metrics["recall"],
               "elapsed_min": (time.time()-start)/60}
        history.append(row); print(row)
        torch.save({"model": model.state_dict(), "epoch": epoch, "data": str(args.data),
                    "model_id": args.model_id}, run / "last.pt")
        if metrics["f1"] > best:
            best, stale = metrics["f1"], 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "data": str(args.data),
                        "model_id": args.model_id}, run / "best.pt")
        else:
            stale += 1
        if stale >= args.patience:
            print(f"Early stopping: epoch {epoch}; mejor F1 val={best:.4f}"); break
    model.load_state_dict(torch.load(run / "best.pt", map_location=device)["model"])
    report = {"model": "FasterRCNN+DINOv3", "backbone": args.model_id,
              "backbone_trainable": args.backbone_trainable, "data": str(args.data),
              "epochs_max": args.epochs, "epochs_completed": len(history),
              "test_class_aware_box_metrics_iou50": evaluate(model, test_loader, device), "history": history}
    (run / "metrics.yaml").write_text(yaml.safe_dump(report, sort_keys=False))
    print(f"Resultados: {run}")


if __name__ == "__main__":
    main()

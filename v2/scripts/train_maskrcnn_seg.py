from pathlib import Path
from datetime import datetime
import math
import random
import time
import yaml

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.transforms import functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = PROJECT_ROOT / "data" / "no_color_crop_vessels_aug" / "data.yaml"
RUN_DIR = PROJECT_ROOT / "experiments" / "train_maskrcnn_seg" / datetime.now().strftime("%Y%m%d_%H%M%S")
EXPORT_DIR = RUN_DIR / "exports"

EPOCHS = 500  # Máximo; el entrenamiento termina antes si validación deja de mejorar.
EARLY_STOPPING_PATIENCE = 30
BATCH = 1
LR = 0.001
MAX_GRAD_NORM = 5.0
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0005
NUM_WORKERS = 0
SEED = 0
SCORE_THRESH = 0.25
MATCH_IOU = 0.50
PRETRAINED = True


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_yaml(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"No existe data.yaml: {path}")
    with path.open("r") as f:
        return yaml.safe_load(f)


def resolve_split_dir(data_cfg: dict, split: str, data_yaml: Path = DATA_YAML) -> Path:
    key = "val" if split == "valid" else split
    split_path = Path(data_cfg[key])
    if not split_path.is_absolute():
        split_path = (data_yaml.parent / split_path).resolve()
    if not split_path.is_dir():
        raise FileNotFoundError(f"No existe carpeta de imagenes para {split}: {split_path}")
    return split_path


def image_to_label_path(image_path: Path) -> Path:
    return image_path.parent.parent / "labels" / f"{image_path.stem}.txt"


def polygon_or_box_to_points(values: np.ndarray, width: int, height: int) -> np.ndarray | None:
    if not np.isfinite(values).all():
        return None
    if len(values) == 4:
        xc, yc, bw, bh = values
        x1 = (xc - bw / 2.0) * width
        y1 = (yc - bh / 2.0) * height
        x2 = (xc + bw / 2.0) * width
        y2 = (yc + bh / 2.0) * height
        points = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    elif len(values) >= 6 and len(values) % 2 == 0:
        points = values.reshape(-1, 2).astype(np.float32)
        points[:, 0] *= width
        points[:, 1] *= height
    else:
        return None

    points[:, 0] = np.clip(points[:, 0], 0, width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, height - 1)
    if len(points) < 3 or not np.isfinite(points).all():
        return None
    return points


def points_to_box(points: np.ndarray) -> list[float] | None:
    x1, y1 = points.min(axis=0)
    x2, y2 = points.max(axis=0)
    if not np.isfinite([x1, y1, x2, y2]).all() or x2 <= x1 or y2 <= y1:
        return None
    return [float(x1), float(y1), float(x2), float(y2)]


def points_to_mask(points: np.ndarray, width: int, height: int) -> np.ndarray:
    mask_image = Image.new("L", (width, height), 0)
    polygon = [(float(x), float(y)) for x, y in points]
    ImageDraw.Draw(mask_image).polygon(polygon, outline=1, fill=1)
    return np.asarray(mask_image, dtype=np.uint8)


class YoloSegInstanceDataset(Dataset):
    def __init__(self, data_yaml: Path, split: str):
        self.data_yaml = data_yaml
        self.split = split
        self.data_cfg = read_yaml(data_yaml)
        self.names = list(self.data_cfg["names"])
        self.images_dir = resolve_split_dir(self.data_cfg, split, self.data_yaml)
        self.image_paths = sorted(
            p for p in self.images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )
        if not self.image_paths:
            raise RuntimeError(f"No hay imagenes en {self.images_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert("RGB")
        width, height = image.size

        boxes = []
        labels = []
        masks = []
        label_path = image_to_label_path(image_path)

        if label_path.is_file():
            with label_path.open("r") as f:
                for line_number, line in enumerate(f, start=1):
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    class_id = int(float(parts[0]))
                    if not 0 <= class_id < len(self.names):
                        raise ValueError(f"Clase {class_id} fuera de rango en {label_path}:{line_number}")
                    values = np.array([float(v) for v in parts[1:]], dtype=np.float32)
                    points = polygon_or_box_to_points(values, width, height)
                    if points is None:
                        continue
                    box = points_to_box(points)
                    if box is None:
                        continue
                    mask = points_to_mask(points, width, height)
                    if mask.sum() == 0:
                        continue
                    boxes.append(box)
                    labels.append(class_id + 1)  # 0 is background for Mask R-CNN.
                    masks.append(mask)

        if not boxes:
            # Dataset generation should have removed empty images, but keep this guard.
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            masks = torch.zeros((0, height, width), dtype=torch.uint8)
            area = torch.zeros((0,), dtype=torch.float32)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
            masks = torch.as_tensor(np.stack(masks), dtype=torch.uint8)
            area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

        target = {
            "boxes": boxes,
            "labels": labels,
            "masks": masks,
            "image_id": torch.tensor([idx]),
            "area": area,
            "iscrowd": torch.zeros((len(labels),), dtype=torch.int64),
        }
        return F.to_tensor(image), target


def collate_fn(batch):
    return tuple(zip(*batch))


def build_model(num_dataset_classes: int):
    weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT if PRETRAINED else None
    model = maskrcnn_resnet50_fpn(weights=weights, weights_backbone=None)
    num_classes_with_background = num_dataset_classes + 1

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes_with_background)

    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        in_features_mask,
        hidden_layer,
        num_classes_with_background,
    )
    return model


def move_targets_to_device(targets, device):
    moved = []
    for target in targets:
        moved.append({k: v.to(device) for k, v in target.items()})
    return moved


def mask_iou_matrix(gt_masks: torch.Tensor, pred_masks: torch.Tensor) -> np.ndarray:
    if gt_masks.numel() == 0 or pred_masks.numel() == 0:
        return np.zeros((gt_masks.shape[0], pred_masks.shape[0]), dtype=np.float32)
    gt = gt_masks.flatten(1).to(device="cpu", dtype=torch.float32)
    pred = pred_masks.flatten(1).to(device="cpu", dtype=torch.float32)
    inter = gt @ pred.T
    union = gt.sum(dim=1, keepdim=True) + pred.sum(dim=1).unsqueeze(0) - inter
    return (inter / torch.clamp(union, min=1.0)).cpu().numpy()


@torch.no_grad()
def evaluate_simple(model, loader, device, num_classes: int):
    model.eval()
    tp = np.zeros(num_classes + 1, dtype=np.int64)
    fp = np.zeros(num_classes + 1, dtype=np.int64)
    fn = np.zeros(num_classes + 1, dtype=np.int64)
    matched_ious = []

    for images, targets in loader:
        images = [img.to(device) for img in images]
        outputs = model(images)

        for output, target in zip(outputs, targets):
            gt_labels = target["labels"]
            gt_masks = target["masks"]
            keep = output["scores"].cpu() >= SCORE_THRESH
            pred_labels = output["labels"].cpu()[keep]
            pred_masks = (output["masks"].cpu()[keep, 0] >= 0.5).to(torch.uint8)

            ious = mask_iou_matrix(gt_masks, pred_masks)
            matched_gt = set()
            matched_pred = set()

            while ious.size and np.max(ious) >= MATCH_IOU:
                gt_idx, pred_idx = np.unravel_index(np.argmax(ious), ious.shape)
                if gt_idx in matched_gt or pred_idx in matched_pred:
                    ious[gt_idx, pred_idx] = -1.0
                    continue
                matched_gt.add(gt_idx)
                matched_pred.add(pred_idx)
                gt_cls = int(gt_labels[gt_idx])
                pred_cls = int(pred_labels[pred_idx])
                if gt_cls == pred_cls:
                    tp[gt_cls] += 1
                    matched_ious.append(float(ious[gt_idx, pred_idx]))
                else:
                    fn[gt_cls] += 1
                    fp[pred_cls] += 1
                ious[gt_idx, :] = -1.0
                ious[:, pred_idx] = -1.0

            for idx, cls in enumerate(gt_labels):
                if idx not in matched_gt:
                    fn[int(cls)] += 1
            for idx, cls in enumerate(pred_labels):
                if idx not in matched_pred:
                    fp[int(cls)] += 1

    total_tp = tp[1:].sum()
    total_fp = fp[1:].sum()
    total_fn = fn[1:].sum()
    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_tp + total_fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "score_thresh": SCORE_THRESH,
        "match_iou": MATCH_IOU,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "mean_matched_mask_iou": float(np.mean(matched_ious)) if matched_ious else 0.0,
        "tp": tp[1:].tolist(),
        "fp": fp[1:].tolist(),
        "fn": fn[1:].tolist(),
    }


def save_checkpoint(model, optimizer, epoch: int, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "data_yaml": str(DATA_YAML),
        },
        path,
    )


def main():
    seed_everything(SEED)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_cfg = read_yaml(DATA_YAML)
    num_classes = int(data_cfg["nc"])
    names = list(data_cfg["names"])

    train_dataset = YoloSegInstanceDataset(DATA_YAML, "train")
    valid_dataset = YoloSegInstanceDataset(DATA_YAML, "valid")
    test_dataset = YoloSegInstanceDataset(DATA_YAML, "test")
    print(f"Dataset: train={len(train_dataset)}, valid={len(valid_dataset)}, test={len(test_dataset)}", flush=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
    )

    print(f"Construyendo Mask R-CNN en {device}; batch={BATCH}, workers={NUM_WORKERS}", flush=True)
    model = build_model(num_classes).to(device)
    print("Modelo listo; iniciando entrenamiento", flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.5)

    best_f1 = -math.inf
    stale_epochs = 0
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        start = time.time()
        epoch_loss = 0.0
        for batch_idx, (images, targets) in enumerate(
            tqdm(train_loader, desc=f"Train {epoch}/{EPOCHS}", leave=False), start=1
        ):
            images = [img.to(device) for img in images]
            targets = move_targets_to_device(targets, device)

            optimizer.zero_grad()
            loss_dict = model(images, targets)
            loss = sum(loss_value for loss_value in loss_dict.values())
            if not torch.isfinite(loss) or any(not torch.isfinite(v) for v in loss_dict.values()):
                details = {key: float(value.detach().cpu()) for key, value in loss_dict.items()}
                raise FloatingPointError(
                    f"Pérdida no finita en epoch={epoch}, batch={batch_idx}: {details}"
                )
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM)
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(f"Gradientes no finitos en epoch={epoch}")
            optimizer.step()
            epoch_loss += float(loss.detach().cpu())

        lr_scheduler.step()
        avg_loss = epoch_loss / max(len(train_loader), 1)
        print(f"Epoch {epoch}: validando...", flush=True)
        valid_metrics = evaluate_simple(model, valid_loader, device, num_classes)
        elapsed_min = (time.time() - start) / 60.0
        row = {
            "epoch": epoch,
            "train_loss": avg_loss,
            "elapsed_min": elapsed_min,
            **{f"valid/{k}": v for k, v in valid_metrics.items() if not isinstance(v, list)},
        }
        history.append(row)
        print(row)

        save_checkpoint(model, optimizer, epoch, RUN_DIR / "weights" / "last.pt")
        if valid_metrics["f1"] > best_f1:
            best_f1 = valid_metrics["f1"]
            save_checkpoint(model, optimizer, epoch, RUN_DIR / "weights" / "best.pt")
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= EARLY_STOPPING_PATIENCE:
            print(f"Early stopping en epoch {epoch}; mejor F1 valid={best_f1:.4f}")
            break

    best = torch.load(RUN_DIR / "weights" / "best.pt", map_location=device)
    model.load_state_dict(best["model_state_dict"])
    print("Evaluando split test...", flush=True)
    test_metrics = evaluate_simple(model, test_loader, device, num_classes)
    output = {
        "model": "maskrcnn_resnet50_fpn",
        "data": str(DATA_YAML),
        "classes": names,
        "epochs": EPOCHS,
        "epochs_completed": len(history),
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "batch": BATCH,
        "test_metrics": test_metrics,
        "history": history,
    }
    metrics_path = EXPORT_DIR / "test_metrics.yaml"
    with metrics_path.open("w") as f:
        yaml.safe_dump(output, f, sort_keys=False, allow_unicode=True)
    print(f"Metricas guardadas en: {metrics_path}")


if __name__ == "__main__":
    main()

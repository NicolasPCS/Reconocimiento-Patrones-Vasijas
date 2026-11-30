import argparse
from pathlib import Path
from datetime import datetime
import random
import time
import yaml

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

try:
    from segment_anything import sam_model_registry
    from segment_anything.utils.transforms import ResizeLongestSide
except ImportError as exc:
    raise ImportError(
        "No se encontro segment_anything. Instala SAM antes de ejecutar este script, por ejemplo:\n"
        "pip install git+https://github.com/facebookresearch/segment-anything.git"
    ) from exc


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = PROJECT_ROOT / "data" / "no_color_crop_vessels_aug" / "data.yaml"
# Descarga manualmente el checkpoint oficial y ajusta esta ruta.
# Ejemplo esperado: checkpoints/sam_vit_b_01ec64.pth
SAM_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "sam_vit_b_01ec64.pth"
MODEL_TYPE = "vit_b"

EPOCHS = 20
EARLY_STOPPING_PATIENCE = 25
BATCH = 16
LR = 1e-5
WEIGHT_DECAY = 0.0
NUM_WORKERS = 0
SEED = 42
IMAGE_SIZE = 1024
SCORE_THRESH = 0.25
MASK_IOU = 0.50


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


def resolve_split_dir(data_cfg: dict, split: str, data_yaml: Path) -> Path:
    key = "val" if split == "valid" else split
    split_path = Path(data_cfg[key])
    if not split_path.is_absolute():
        split_path = (data_yaml.parent / split_path).resolve()
    if not split_path.is_dir():
        raise FileNotFoundError(f"No existe carpeta de imagenes para {split}: {split_path}")
    return split_path


def image_to_label_path(image_path: Path) -> Path:
    return image_path.parent.parent / "labels" / f"{image_path.stem}.txt"


def yolo_values_to_points(values: np.ndarray, width: int, height: int) -> np.ndarray | None:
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
    return points if len(points) >= 3 else None


def points_to_box(points: np.ndarray) -> np.ndarray | None:
    x1, y1 = points.min(axis=0)
    x2, y2 = points.max(axis=0)
    if x2 <= x1 or y2 <= y1:
        return None
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def points_to_mask(points: np.ndarray, width: int, height: int) -> np.ndarray:
    mask_image = Image.new("L", (width, height), 0)
    polygon = [(float(x), float(y)) for x, y in points]
    ImageDraw.Draw(mask_image).polygon(polygon, outline=1, fill=1)
    return np.asarray(mask_image, dtype=np.uint8)


class SamPromptDataset(Dataset):
    """
    Dataset de instancias para fine-tuning class-agnostic de SAM.

    Cada muestra es una imagen completa + una caja prompt + una mascara objetivo.
    La etiqueta de clase se conserva solo como metadato, SAM no predice clases.
    """

    def __init__(self, data_yaml: Path, split: str, image_size: int = IMAGE_SIZE, max_instances: int | None = None):
        self.data_yaml = data_yaml
        self.split = split
        self.image_size = image_size
        self.data_cfg = read_yaml(data_yaml)
        self.images_dir = resolve_split_dir(self.data_cfg, split, data_yaml)
        self.transform = ResizeLongestSide(image_size)
        self.instances = []
        self._index_instances()
        if max_instances is not None:
            self.instances = self.instances[:max_instances]
        if not self.instances:
            raise RuntimeError(f"No se encontraron instancias para split={split}")

    def _index_instances(self):
        image_paths = sorted(
            p for p in self.images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )
        for image_path in image_paths:
            image = Image.open(image_path).convert("RGB")
            width, height = image.size
            label_path = image_to_label_path(image_path)
            if not label_path.is_file():
                continue
            with label_path.open("r") as f:
                for line_idx, line in enumerate(f):
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    class_id = int(float(parts[0]))
                    values = np.array([float(v) for v in parts[1:]], dtype=np.float32)
                    points = yolo_values_to_points(values, width, height)
                    if points is None:
                        continue
                    box = points_to_box(points)
                    if box is None:
                        continue
                    self.instances.append(
                        {
                            "image_path": image_path,
                            "class_id": class_id,
                            "line_idx": line_idx,
                            "box": box,
                            "points": points,
                        }
                    )

    def __len__(self) -> int:
        return len(self.instances)

    def __getitem__(self, idx: int):
        item = self.instances[idx]
        image = Image.open(item["image_path"]).convert("RGB")
        original_size = image.size[::-1]  # H, W
        image_np = np.asarray(image)
        mask_np = points_to_mask(item["points"], image.size[0], image.size[1])

        resized_image = self.transform.apply_image(image_np)
        input_size = resized_image.shape[:2]  # H, W before padding
        image_tensor = torch.as_tensor(resized_image).permute(2, 0, 1).float()

        resized_mask = Image.fromarray(mask_np).resize(
            (input_size[1], input_size[0]),
            resample=Image.Resampling.NEAREST,
        )
        mask_tensor = torch.from_numpy(np.asarray(resized_mask, dtype=np.float32))[None, :, :]

        padded_mask = torch.zeros((1, self.image_size, self.image_size), dtype=torch.float32)
        padded_mask[:, : input_size[0], : input_size[1]] = mask_tensor

        box = self.transform.apply_boxes(item["box"][None, :], original_size)[0]
        return {
            "image": image_tensor,
            "gt_mask": padded_mask,
            "box": torch.as_tensor(box, dtype=torch.float32),
            "original_size": torch.as_tensor(original_size, dtype=torch.int64),
            "input_size": torch.as_tensor(input_size, dtype=torch.int64),
            "class_id": torch.tensor(item["class_id"], dtype=torch.int64),
        }


def collate_fn(batch):
    # BATCH=1 by default. Keep explicit for clarity and future extension.
    return batch


def dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    probs = probs.flatten(1)
    targets = targets.flatten(1)
    intersection = (probs * targets).sum(dim=1)
    denominator = probs.sum(dim=1) + targets.sum(dim=1)
    return 1.0 - ((2.0 * intersection + eps) / (denominator + eps)).mean()


def mask_iou_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    pred = torch.sigmoid(logits) >= 0.5
    gt = targets >= 0.5
    inter = (pred & gt.bool()).sum().float()
    union = (pred | gt.bool()).sum().float()
    if union.item() == 0:
        return 0.0
    return float((inter / union).detach().cpu())


def prepare_sam(checkpoint: Path):
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"No existe checkpoint SAM: {checkpoint}\n"
            "Descarga el checkpoint oficial de SAM ViT-B y colócalo en esa ruta, "
            "o indica su ubicación con --checkpoint /ruta/al/checkpoint.pth."
        )
    sam = sam_model_registry[MODEL_TYPE](checkpoint=str(checkpoint))
    sam.train()

    for param in sam.image_encoder.parameters():
        param.requires_grad = False
    for param in sam.prompt_encoder.parameters():
        param.requires_grad = False
    for param in sam.mask_decoder.parameters():
        param.requires_grad = True
    return sam


def preprocess_image(sam, image: torch.Tensor, device: torch.device) -> torch.Tensor:
    image = image.to(device)
    return sam.preprocess(image)


def forward_instance(sam, sample: dict, device: torch.device):
    image = preprocess_image(sam, sample["image"].to(device), device)
    gt_mask = sample["gt_mask"].to(device)
    box = sample["box"].to(device)[None, :]

    with torch.no_grad():
        image_embedding = sam.image_encoder(image[None, :, :, :])
        sparse_embeddings, dense_embeddings = sam.prompt_encoder(points=None, boxes=box, masks=None)

    low_res_masks, iou_predictions = sam.mask_decoder(
        image_embeddings=image_embedding,
        image_pe=sam.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_embeddings,
        dense_prompt_embeddings=dense_embeddings,
        multimask_output=False,
    )
    target_low_res = F.interpolate(gt_mask[None, :, :, :], size=low_res_masks.shape[-2:], mode="nearest")
    return low_res_masks, target_low_res, iou_predictions


@torch.no_grad()
def evaluate(
    sam,
    loader,
    device,
    score_thresh: float,
    mask_iou_thresh: float,
    description: str = "Evaluación",
):
    sam.eval()
    losses = []
    ious = []
    tp = fp = fn = 0
    progress_bar = tqdm(loader, desc=description, unit="lote", leave=False)
    for batch in progress_bar:
        sample = batch[0]
        logits, target, predicted_iou = forward_instance(sam, sample, device)
        bce = F.binary_cross_entropy_with_logits(logits, target)
        loss = bce + dice_loss(logits, target)
        losses.append(float(loss.detach().cpu()))
        mask_iou = mask_iou_from_logits(logits, target)
        ious.append(mask_iou)
        progress_bar.set_postfix(
            perdida=f"{losses[-1]:.4f}",
            IoU=f"{ious[-1]:.3f}",
        )
        if float(predicted_iou.max().cpu()) < score_thresh:
            fn += 1
        elif mask_iou >= mask_iou_thresh:
            tp += 1
        else:
            fp += 1
            fn += 1
    sam.train()
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "mean_mask_iou": float(np.mean(ious)) if ious else 0.0,
        "score_thresh": score_thresh,
        "mask_iou_threshold": mask_iou_thresh,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "instances": len(ious),
    }


def save_checkpoint(sam, optimizer, epoch: int, path: Path, checkpoint: Path, data_yaml: Path, best_f1: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_type": MODEL_TYPE,
            "sam_checkpoint": str(checkpoint),
            "mask_decoder_state_dict": sam.mask_decoder.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "data_yaml": str(data_yaml),
            "best_f1": best_f1,
        },
        path,
    )


def main():
    parser = argparse.ArgumentParser(description="Fine-tunea el decoder de SAM con prompts de caja ground truth.")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data/no_color_crop_vessels_aug/data.yaml")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=SAM_CHECKPOINT,
        help="Ruta al checkpoint base de SAM ViT-B (por defecto: %(default)s)",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--score-thresh", type=float, default=SCORE_THRESH)
    parser.add_argument("--mask-iou", type=float, default=MASK_IOU)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", type=Path, help="Checkpoint last_mask_decoder.pt para continuar la corrida")
    args = parser.parse_args()

    data_yaml = args.data.resolve()
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file():
        parser.error(
            f"No existe el checkpoint SAM: {checkpoint}. "
            "Descarga los pesos oficiales de SAM ViT-B o indica su ubicación "
            "con --checkpoint /ruta/al/checkpoint.pth."
        )

    seed_everything(args.seed)
    device = torch.device(args.device)
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S") + ("_resume" if args.resume else "")
    run_dir = PROJECT_ROOT / "experiments" / "train_sam_mask_decoder" / run_name
    export_dir = run_dir / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = SamPromptDataset(data_yaml, "train", image_size=args.image_size)
    valid_dataset = SamPromptDataset(data_yaml, "valid", image_size=args.image_size)
    test_dataset = SamPromptDataset(data_yaml, "test", image_size=args.image_size)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate_fn,
    )
    valid_loader = DataLoader(valid_dataset, batch_size=1, shuffle=False, num_workers=args.workers, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=args.workers, collate_fn=collate_fn)

    sam = prepare_sam(checkpoint).to(device)
    optimizer = torch.optim.AdamW(sam.mask_decoder.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_f1 = -1.0
    start_epoch = 1
    if args.resume:
        resume_path = args.resume.resolve()
        if not resume_path.is_file():
            parser.error(f"No existe checkpoint de reanudación: {resume_path}")
        state = torch.load(resume_path, map_location=device)
        sam.mask_decoder.load_state_dict(state["mask_decoder_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        start_epoch = int(state["epoch"]) + 1
        best_f1 = float(state.get("best_f1", best_f1))
        if start_epoch > args.epochs:
            parser.error(f"El checkpoint ya está en epoch {start_epoch - 1}; --epochs debe ser mayor")
        print(f"Reanudando desde epoch {start_epoch}; checkpoint: {resume_path}", flush=True)

    stale_epochs = 0
    history = []
    epoch_progress = tqdm(
        range(start_epoch, args.epochs + 1),
        desc="Épocas",
        unit="época",
    )
    for epoch in epoch_progress:
        start = time.time()
        train_losses = []
        train_ious = []
        sam.train()

        batch_progress = tqdm(
            train_loader,
            desc=f"Entrenamiento {epoch}/{args.epochs}",
            unit="lote",
            leave=False,
        )
        for batch in batch_progress:
            # BATCH=1 by default. If increased, process sequentially to keep SAM prompt shapes simple.
            optimizer.zero_grad()
            batch_loss = 0.0
            batch_iou = []
            for sample in batch:
                logits, target, _ = forward_instance(sam, sample, device)
                bce = F.binary_cross_entropy_with_logits(logits, target)
                loss = bce + dice_loss(logits, target)
                batch_loss = batch_loss + loss
                batch_iou.append(mask_iou_from_logits(logits.detach(), target.detach()))

            batch_loss = batch_loss / len(batch)
            batch_loss.backward()
            optimizer.step()
            batch_loss_value = float(batch_loss.detach().cpu())
            train_losses.append(batch_loss_value)
            train_ious.extend(batch_iou)
            batch_progress.set_postfix(
                perdida=f"{batch_loss_value:.4f}",
                IoU=f"{np.mean(batch_iou):.3f}",
            )

        valid_metrics = evaluate(
            sam,
            valid_loader,
            device,
            args.score_thresh,
            args.mask_iou,
            description=f"Validación {epoch}/{args.epochs}",
        )
        elapsed_min = (time.time() - start) / 60.0
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "train_mask_iou": float(np.mean(train_ious)) if train_ious else 0.0,
            "valid_loss": valid_metrics["loss"],
            "valid_mean_mask_iou": valid_metrics["mean_mask_iou"],
            "valid_precision": valid_metrics["precision"],
            "valid_recall": valid_metrics["recall"],
            "valid_f1": valid_metrics["f1"],
            "elapsed_min": elapsed_min,
        }
        history.append(row)
        tqdm.write(str(row))
        epoch_progress.set_postfix(
            train_loss=f"{row['train_loss']:.4f}",
            val_loss=f"{row['valid_loss']:.4f}",
            val_F1=f"{row['valid_f1']:.3f}",
        )

        improved = valid_metrics["f1"] > best_f1
        if improved:
            best_f1 = valid_metrics["f1"]
            stale_epochs = 0
        else:
            stale_epochs += 1
        save_checkpoint(sam, optimizer, epoch, run_dir / "weights" / "last_mask_decoder.pt", checkpoint, data_yaml, best_f1)
        if improved:
            save_checkpoint(sam, optimizer, epoch, run_dir / "weights" / "best_mask_decoder.pt", checkpoint, data_yaml, best_f1)
        if stale_epochs >= args.patience:
            print(f"Early stopping en epoch {epoch}; mejor F1 valid={best_f1:.4f}")
            break

    best = torch.load(run_dir / "weights" / "best_mask_decoder.pt", map_location=device)
    sam.mask_decoder.load_state_dict(best["mask_decoder_state_dict"])
    test_metrics = evaluate(
        sam,
        test_loader,
        device,
        args.score_thresh,
        args.mask_iou,
        description="Prueba",
    )
    output = {
        "model": "sam_mask_decoder_finetune",
        "model_type": MODEL_TYPE,
        "sam_checkpoint": str(checkpoint),
        "data": str(data_yaml),
        "epochs": args.epochs,
        "epochs_completed": start_epoch - 1 + len(history),
        "epochs_this_run": len(history),
        "early_stopping_patience": args.patience,
        "batch": args.batch,
        "seed": args.seed,
        "image_size": args.image_size,
        "note": "SAM es class-agnostic. La evaluacion usa cajas ground truth como prompts; es segmentacion con localizacion oracle, no end-to-end comparable con detectores.",
        "test_metrics": test_metrics,
        "history": history,
    }
    metrics_path = export_dir / "test_metrics.yaml"
    with metrics_path.open("w") as f:
        yaml.safe_dump(output, f, sort_keys=False, allow_unicode=True)
    print(f"Metricas guardadas en: {metrics_path}")


if __name__ == "__main__":
    main()

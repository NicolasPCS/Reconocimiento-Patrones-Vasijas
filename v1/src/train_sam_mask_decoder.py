from pathlib import Path
import random
import time
import yaml

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from segment_anything import sam_model_registry
    from segment_anything.utils.transforms import ResizeLongestSide
except ImportError as exc:
    raise ImportError(
        "No se encontro segment_anything. Instala SAM antes de ejecutar este script, por ejemplo:\n"
        "pip install git+https://github.com/facebookresearch/segment-anything.git"
    ) from exc


PROJECT_ROOT = Path("/home/isipiran/Reconocimiento-Patrones-Vasijas")
DATA_YAML = PROJECT_ROOT / "data" / "yolov11_15classes" / "data.yaml"
RUN_DIR = PROJECT_ROOT / "runs" / "segment" / "sam_vit_b_mask_decoder_15classes"
EXPORT_DIR = RUN_DIR / "exports"

# Descarga manualmente el checkpoint oficial y ajusta esta ruta.
# Ejemplo esperado: checkpoints/sam_vit_b_01ec64.pth
SAM_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "sam_vit_b_01ec64.pth"
MODEL_TYPE = "vit_b"

EPOCHS = 20
BATCH = 1
LR = 1e-5
WEIGHT_DECAY = 0.0
NUM_WORKERS = 0
SEED = 0
IMAGE_SIZE = 1024
MAX_TRAIN_INSTANCES = None  # Usa un int para debug rapido, por ejemplo 200.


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


def resolve_split_dir(data_cfg: dict, split: str) -> Path:
    key = "val" if split == "valid" else split
    split_path = Path(data_cfg[key])
    if not split_path.is_absolute():
        split_path = (DATA_YAML.parent / split_path).resolve()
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
        self.images_dir = resolve_split_dir(self.data_cfg, split)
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


def prepare_sam():
    if not SAM_CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"No existe SAM_CHECKPOINT: {SAM_CHECKPOINT}\n"
            "Descarga el checkpoint oficial de SAM y actualiza la ruta en este script."
        )
    sam = sam_model_registry[MODEL_TYPE](checkpoint=str(SAM_CHECKPOINT))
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
def evaluate(sam, loader, device):
    sam.eval()
    losses = []
    ious = []
    for batch in loader:
        sample = batch[0]
        logits, target, _ = forward_instance(sam, sample, device)
        bce = F.binary_cross_entropy_with_logits(logits, target)
        loss = bce + dice_loss(logits, target)
        losses.append(float(loss.detach().cpu()))
        ious.append(mask_iou_from_logits(logits, target))
    sam.train()
    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "mask_iou": float(np.mean(ious)) if ious else 0.0,
    }


def save_checkpoint(sam, optimizer, epoch: int, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_type": MODEL_TYPE,
            "sam_checkpoint": str(SAM_CHECKPOINT),
            "mask_decoder_state_dict": sam.mask_decoder.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "data_yaml": str(DATA_YAML),
        },
        path,
    )


def main():
    seed_everything(SEED)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset = SamPromptDataset(DATA_YAML, "train", max_instances=MAX_TRAIN_INSTANCES)
    valid_dataset = SamPromptDataset(DATA_YAML, "valid")
    test_dataset = SamPromptDataset(DATA_YAML, "test")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
    )
    valid_loader = DataLoader(valid_dataset, batch_size=1, shuffle=False, num_workers=NUM_WORKERS, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=NUM_WORKERS, collate_fn=collate_fn)

    sam = prepare_sam().to(device)
    optimizer = torch.optim.AdamW(sam.mask_decoder.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_iou = -1.0
    history = []
    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        train_losses = []
        train_ious = []
        sam.train()

        for batch in train_loader:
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
            train_losses.append(float(batch_loss.detach().cpu()))
            train_ious.extend(batch_iou)

        valid_metrics = evaluate(sam, valid_loader, device)
        elapsed_min = (time.time() - start) / 60.0
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "train_mask_iou": float(np.mean(train_ious)) if train_ious else 0.0,
            "valid_loss": valid_metrics["loss"],
            "valid_mask_iou": valid_metrics["mask_iou"],
            "elapsed_min": elapsed_min,
        }
        history.append(row)
        print(row)

        save_checkpoint(sam, optimizer, epoch, RUN_DIR / "weights" / "last_mask_decoder.pt")
        if valid_metrics["mask_iou"] > best_iou:
            best_iou = valid_metrics["mask_iou"]
            save_checkpoint(sam, optimizer, epoch, RUN_DIR / "weights" / "best_mask_decoder.pt")

    test_metrics = evaluate(sam, test_loader, device)
    output = {
        "model": "sam_mask_decoder_finetune",
        "model_type": MODEL_TYPE,
        "sam_checkpoint": str(SAM_CHECKPOINT),
        "data": str(DATA_YAML),
        "epochs": EPOCHS,
        "batch": BATCH,
        "note": "SAM es class-agnostic: este script entrena mascara con prompt de caja, no clasificacion de 15 clases.",
        "test_metrics": test_metrics,
        "history": history,
    }
    metrics_path = EXPORT_DIR / "test_metrics.yaml"
    with metrics_path.open("w") as f:
        yaml.safe_dump(output, f, sort_keys=False, allow_unicode=True)
    print(f"Metricas guardadas en: {metrics_path}")


if __name__ == "__main__":
    main()

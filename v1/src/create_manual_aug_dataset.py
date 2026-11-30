from __future__ import annotations

import argparse
import math
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageEnhance, ImageFilter


PROJECT_ROOT = Path("/home/isipiran/Reconocimiento-Patrones-Vasijas")
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "yolov11_Ceramica-Arica-1"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "yolov11_Ceramica-Arica-1_manual_aug"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class LabelObject:
    class_id: int
    values: np.ndarray
    is_polygon: bool


@dataclass(frozen=True)
class Augmentation:
    name: str
    kind: str
    shear_x: float = 0.0
    shear_y: float = 0.0
    blur_radius: float = 0.0
    noise_std: float = 0.0
    brightness: float = 1.0
    contrast: float = 1.0


# Default: 6 new variants per training image.
DEFAULT_AUGMENTATIONS = [
    Augmentation(name="rot180", kind="rot180"),
    Augmentation(name="shear_x_pos10", kind="shear", shear_x=math.tan(math.radians(10.0))),
    Augmentation(name="shear_x_neg10", kind="shear", shear_x=math.tan(math.radians(-10.0))),
    Augmentation(name="shear_y_pos8", kind="shear", shear_y=math.tan(math.radians(8.0))),
    Augmentation(name="gaussian_blur", kind="blur", blur_radius=1.1),
    Augmentation(name="gaussian_noise", kind="noise", noise_std=8.0),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a manually augmented YOLO segmentation dataset for archaeological vessel patterns."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--augment-valid-test",
        action="store_true",
        help="Also augment valid/test. Not recommended for fair evaluation.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete output directory before generating the new dataset.",
    )
    return parser.parse_args()


def read_yaml(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"No existe el archivo YAML: {path}")
    with path.open("r") as f:
        return yaml.safe_load(f)


def write_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def list_images(images_dir: Path) -> list[Path]:
    if not images_dir.is_dir():
        raise FileNotFoundError(f"No existe la carpeta de imagenes: {images_dir}")
    return sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def image_to_label_path(image_path: Path) -> Path:
    return image_path.parent.parent / "labels" / f"{image_path.stem}.txt"


def parse_label_file(label_path: Path) -> list[LabelObject]:
    if not label_path.is_file():
        return []

    objects = []
    with label_path.open("r") as f:
        for line_idx, line in enumerate(f):
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) < 5:
                print(f"Etiqueta ignorada por pocos valores: {label_path}:{line_idx + 1}")
                continue

            class_id = int(float(parts[0]))
            values = np.array([float(v) for v in parts[1:]], dtype=np.float32)
            if len(values) == 4:
                objects.append(LabelObject(class_id=class_id, values=values, is_polygon=False))
            elif len(values) >= 6 and len(values) % 2 == 0:
                objects.append(LabelObject(class_id=class_id, values=values, is_polygon=True))
            else:
                print(f"Etiqueta ignorada por formato inesperado: {label_path}:{line_idx + 1}")
    return objects


def box_to_points(values: np.ndarray) -> np.ndarray:
    xc, yc, width, height = values
    x1 = xc - width / 2.0
    y1 = yc - height / 2.0
    x2 = xc + width / 2.0
    y2 = yc + height / 2.0
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)


def points_to_box(points: np.ndarray) -> np.ndarray | None:
    x_min, y_min = points.min(axis=0)
    x_max, y_max = points.max(axis=0)
    width = x_max - x_min
    height = y_max - y_min
    if width <= 1e-6 or height <= 1e-6:
        return None
    return np.array([(x_min + x_max) / 2.0, (y_min + y_max) / 2.0, width, height], dtype=np.float32)


def object_to_points(obj: LabelObject) -> np.ndarray:
    if obj.is_polygon:
        return obj.values.reshape(-1, 2).astype(np.float32)
    return box_to_points(obj.values)


def clip_points(points: np.ndarray) -> np.ndarray:
    clipped = points.copy()
    clipped[:, 0] = np.clip(clipped[:, 0], 0.0, 1.0)
    clipped[:, 1] = np.clip(clipped[:, 1], 0.0, 1.0)
    return clipped


def transform_points(points: np.ndarray, aug: Augmentation) -> np.ndarray:
    transformed = points.copy()

    if aug.kind == "rot180":
        transformed[:, 0] = 1.0 - transformed[:, 0]
        transformed[:, 1] = 1.0 - transformed[:, 1]
        return clip_points(transformed)

    if aug.kind == "shear":
        centered = transformed - 0.5
        x_new = centered[:, 0] + aug.shear_x * centered[:, 1]
        y_new = centered[:, 1] + aug.shear_y * centered[:, 0]
        transformed = np.stack([x_new, y_new], axis=1) + 0.5
        return clip_points(transformed)

    return transformed


def format_label_object(obj: LabelObject, aug: Augmentation | None = None) -> str | None:
    if aug is None or aug.kind in {"blur", "noise", "color"}:
        values = obj.values
    else:
        points = transform_points(object_to_points(obj), aug)
        if obj.is_polygon:
            values = points.reshape(-1)
        else:
            box = points_to_box(points)
            if box is None:
                return None
            values = box

    values = np.clip(values, 0.0, 1.0)
    values_str = " ".join(f"{float(v):.6f}" for v in values)
    return f"{obj.class_id} {values_str}"


def save_label_file(objects: list[LabelObject], output_label: Path, aug: Augmentation | None = None) -> None:
    output_label.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for obj in objects:
        formatted = format_label_object(obj, aug)
        if formatted is not None:
            lines.append(formatted)
    with output_label.open("w") as f:
        if lines:
            f.write("\n".join(lines) + "\n")


def apply_image_augmentation(image: Image.Image, aug: Augmentation, rng: np.random.Generator) -> Image.Image:
    image = image.convert("RGB")

    if aug.kind == "rot180":
        return image.rotate(180)

    if aug.kind == "shear":
        width, height = image.size
        shear_x_px = aug.shear_x * width / height
        shear_y_px = aug.shear_y * height / width
        matrix = (
            1.0,
            -shear_x_px,
            shear_x_px * height / 2.0,
            -shear_y_px,
            1.0,
            shear_y_px * width / 2.0,
        )
        return image.transform(
            image.size,
            Image.Transform.AFFINE,
            matrix,
            resample=Image.Resampling.BICUBIC,
            fillcolor=(114, 114, 114),
        )

    if aug.kind == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=aug.blur_radius))

    if aug.kind == "noise":
        array = np.asarray(image).astype(np.float32)
        noise = rng.normal(0.0, aug.noise_std, size=array.shape)
        noisy = np.clip(array + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(noisy)

    if aug.kind == "color":
        image = ImageEnhance.Brightness(image).enhance(aug.brightness)
        image = ImageEnhance.Contrast(image).enhance(aug.contrast)
        return image

    raise ValueError(f"Augmentation desconocida: {aug.kind}")


def copy_original_sample(image_path: Path, output_images_dir: Path, output_labels_dir: Path) -> None:
    label_path = image_to_label_path(image_path)
    target_image = output_images_dir / image_path.name
    target_label = output_labels_dir / f"{image_path.stem}.txt"
    shutil.copy2(image_path, target_image)
    if label_path.exists():
        shutil.copy2(label_path, target_label)
    else:
        target_label.touch()


def augment_sample(
    image_path: Path,
    objects: list[LabelObject],
    output_images_dir: Path,
    output_labels_dir: Path,
    augmentations: list[Augmentation],
    rng: np.random.Generator,
) -> None:
    image = Image.open(image_path).convert("RGB")
    for aug in augmentations:
        output_stem = f"{image_path.stem}__aug_{aug.name}"
        output_image = output_images_dir / f"{output_stem}{image_path.suffix.lower()}"
        output_label = output_labels_dir / f"{output_stem}.txt"

        aug_image = apply_image_augmentation(image, aug, rng)
        aug_image.save(output_image, quality=95)
        save_label_file(objects, output_label, aug)


def process_split(
    input_dir: Path,
    output_dir: Path,
    split: str,
    augment: bool,
    augmentations: list[Augmentation],
    rng: np.random.Generator,
) -> tuple[int, int]:
    input_images_dir = input_dir / split / "images"
    output_images_dir = output_dir / split / "images"
    output_labels_dir = output_dir / split / "labels"
    output_images_dir.mkdir(parents=True, exist_ok=True)
    output_labels_dir.mkdir(parents=True, exist_ok=True)

    images = list_images(input_images_dir)
    for image_path in images:
        copy_original_sample(image_path, output_images_dir, output_labels_dir)
        if augment:
            objects = parse_label_file(image_to_label_path(image_path))
            augment_sample(image_path, objects, output_images_dir, output_labels_dir, augmentations, rng)

    output_count = len(list_images(output_images_dir))
    return len(images), output_count


def write_output_yaml(input_dir: Path, output_dir: Path) -> None:
    source_yaml = read_yaml(input_dir / "data.yaml")
    output_yaml = dict(source_yaml)
    output_yaml["train"] = "../train/images"
    output_yaml["val"] = "../valid/images"
    output_yaml["test"] = "../test/images"
    output_yaml["manual_augmentation"] = {
        "source_dataset": str(input_dir),
        "train_only_by_default": True,
        "augmentations_per_image": len(DEFAULT_AUGMENTATIONS),
        "augmentations": [aug.name for aug in DEFAULT_AUGMENTATIONS],
    }
    write_yaml(output_dir / "data.yaml", output_yaml)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()

    if not input_dir.exists():
        raise FileNotFoundError(f"No existe el dataset de entrada: {input_dir}")
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"El directorio de salida ya existe: {output_dir}. Usa --overwrite para regenerarlo."
            )
        shutil.rmtree(output_dir)

    split_rows = []
    for split in ["train", "valid", "test"]:
        augment = split == "train" or args.augment_valid_test
        input_count, output_count = process_split(
            input_dir=input_dir,
            output_dir=output_dir,
            split=split,
            augment=augment,
            augmentations=DEFAULT_AUGMENTATIONS,
            rng=rng,
        )
        split_rows.append((split, input_count, output_count, augment))

    write_output_yaml(input_dir, output_dir)

    print(f"Nuevo dataset creado en: {output_dir}")
    print(f"YAML: {output_dir / 'data.yaml'}")
    print("\nConteo de imagenes:")
    total_input = 0
    total_output = 0
    for split, input_count, output_count, augment in split_rows:
        total_input += input_count
        total_output += output_count
        mode = "augmentado" if augment else "copiado"
        print(f"  {split:5s} | entrada: {input_count:4d} | salida: {output_count:5d} | {mode}")
    print(f"  total | entrada: {total_input:4d} | salida: {total_output:5d}")


if __name__ == "__main__":
    main()

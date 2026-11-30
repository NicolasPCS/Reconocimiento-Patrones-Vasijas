#!/usr/bin/env python3
"""Aumenta el split train de un dataset YOLO y copia valid/test sin cambios."""
import argparse
import json
import random
import shutil
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw

MODEL_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def image_dir(root, cfg, value):
    raw = Path(value)
    base = Path(cfg.get("path", "."))
    if not base.is_absolute():
        base = root / base
    options = [raw, base / raw, root / raw, root / Path(*raw.parts[1:])]
    return next((p.resolve() for p in options if p.is_dir()), (base / raw).resolve())


def read_labels(path):
    boxes, box_classes, polygons, classes, passthrough = [], [], [], [], []
    if not path.exists():
        return boxes, box_classes, polygons, classes, passthrough
    for line in path.read_text().splitlines():
        p = line.split()
        try:
            cls, values = int(p[0]), np.asarray([float(x) for x in p[1:]], dtype=np.float32)
            if len(values) == 4:
                x, y, w, h = values
                boxes.append([x-w/2, y-h/2, x+w/2, y+h/2])
                box_classes.append(cls)
            elif len(values) >= 6 and len(values) % 2 == 0:
                polygons.append(values.reshape(-1, 2))
                classes.append(cls)
            else:
                passthrough.append(line)
        except (ValueError, IndexError):
            passthrough.append(line)
    return boxes, box_classes, polygons, classes, passthrough


def transform_list(profile, args, seed):
    geo = [
        A.Affine(scale=(args.scale_min, args.scale_max), translate_percent=(-args.translate, args.translate),
                 rotate=(-args.rotate, args.rotate), shear=(-args.shear, args.shear), p=args.p_geometry),
        A.Perspective(scale=(args.perspective_min, args.perspective_max), p=args.p_geometry),
        A.HorizontalFlip(p=args.p_geometry), A.VerticalFlip(p=args.p_geometry), A.RandomRotate90(p=args.p_geometry),
    ]
    photo = [
        A.RandomBrightnessContrast(brightness_limit=args.brightness, contrast_limit=args.contrast, p=args.p_photometric),
        A.CLAHE(clip_limit=(args.clahe_min, args.clahe_max), p=args.p_photometric),
        A.GaussianBlur(blur_limit=(3, args.blur_max if args.blur_max % 2 else args.blur_max - 1), p=args.p_photometric),
        A.GaussNoise(std_range=(args.noise_min, args.noise_max), p=args.p_photometric),
        A.RandomGamma(gamma_limit=(args.gamma_min, args.gamma_max), p=args.p_photometric),
    ]
    if profile == "geometry":
        selected_geo, selected_photo = random.sample(geo, random.randint(1, len(geo))), []
    elif profile == "photometric":
        selected_geo, selected_photo = [], random.sample(photo, random.randint(1, len(photo)))
    else:
        selected_geo = random.sample(geo, random.randint(1, 2))
        selected_photo = random.sample(photo, random.randint(1, 2))
    geometry = A.Compose(selected_geo, bbox_params=A.BboxParams(format="pascal_voc", label_fields=["bbox_classes"],
                                                                 min_area=0, min_visibility=0),
                         keypoint_params=A.KeypointParams(format="xy", label_fields=["point_ids"],
                                                          remove_invisible=False), seed=seed) if selected_geo else None
    photometric = A.Compose(selected_photo, seed=seed + 1) if selected_photo else None
    return geometry, photometric


def background_color(image):
    """Estima el fondo con la mediana de una franja del perímetro."""
    h, w = image.shape[:2]
    band = max(1, min(h, w) // 25)
    border = np.concatenate((image[:band].reshape(-1, 3), image[-band:].reshape(-1, 3),
                             image[:, :band].reshape(-1, 3), image[:, -band:].reshape(-1, 3)))
    return np.median(border, axis=0).astype(np.uint8)


def crop_augmented(result, polygons, poly_classes, original_size, bg):
    """Recorta al área original transformada, ampliándola a todas las anotaciones."""
    cw, ch = result["image"].shape[1], result["image"].shape[0]
    core = np.asarray([point for point, tag in zip(result["keypoints"], result["point_ids"]) if tag < 0], dtype=np.float32)
    box_points = []
    for x1, y1, x2, y2 in result["bboxes"]:
        box_points.extend(((x1, y1), (x2, y2)))
    poly_points = [[] for _ in polygons]
    for point, tag in zip(result["keypoints"], result["point_ids"]):
        if tag >= 0:
            poly_points[int(tag) // 100000].append(point)
    extents = [*core.tolist(), *box_points]
    extents.extend(point for poly in poly_points for point in poly)
    x0 = max(0, int(np.floor(min(point[0] for point in extents))))
    y0 = max(0, int(np.floor(min(point[1] for point in extents))))
    x1 = min(cw, int(np.ceil(max(point[0] for point in extents))))
    y1 = min(ch, int(np.ceil(max(point[1] for point in extents))))
    image = result["image"].copy()
    mask = result["mask"] > 0
    image[~mask] = bg
    image = image[y0:y1, x0:x1]
    boxes = []
    for a, b, c, d in result["bboxes"]:
        boxes.append([max(0, a-x0), max(0, b-y0), min(x1-x0, c-x0), min(y1-y0, d-y0)])
    out_polys = [[(max(0, min(x1-x0, p[0]-x0))/(x1-x0),
                   max(0, min(y1-y0, p[1]-y0))/(y1-y0)) for p in poly] for poly in poly_points]
    return image, boxes, out_polys, (x0, y0, x1, y1)


def make_preview(image, result, polygons, poly_classes, boxes, box_classes, out):
    original = image.copy()
    transformed = Image.fromarray(result["image"])
    for canvas, points, labels, rects, rect_labels in (
        (original, polygons, poly_classes, boxes, box_classes),
        (transformed, result["polygons"], result["polygon_classes"], result["bboxes"], result["bbox_classes"]),
    ):
        draw = ImageDraw.Draw(canvas)
        w, h = canvas.size
        for poly, cls in zip(points, labels):
            xy = [(float(x)*w, float(y)*h) for x, y in poly]
            if len(xy) >= 3:
                draw.polygon(xy, outline="lime", width=2)
        for box, cls in zip(rects, rect_labels):
            x1, y1, x2, y2 = box
            draw.rectangle((x1*w, y1*h, x2*w, y2*h), outline="red", width=2)
    height = max(original.height, transformed.height)
    sheet = Image.new("RGB", (original.width + transformed.width, height), "white")
    sheet.paste(original, (0, 0)); sheet.paste(transformed, (original.width, 0))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, default=Path("/home/isipiran/Reconocimiento-Patrones-Vasijas/v2/data/no_color_crop_vessels"))
    p.add_argument("--output-dir", type=Path, default=Path("/home/isipiran/Reconocimiento-Patrones-Vasijas/v2/data/no_color_crop_vessels_aug"))
    p.add_argument("--copies", type=int, default=6)
    p.add_argument("--profile", choices=("geometry", "photometric", "balanced"), default="balanced")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--preview", type=int, default=20)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--rotate", type=float, default=60)
    p.add_argument("--scale-min", type=float, default=0.75); p.add_argument("--scale-max", type=float, default=1.25)
    p.add_argument("--translate", type=float, default=0.10); p.add_argument("--shear", type=float, default=15)
    p.add_argument("--perspective-min", type=float, default=0.02); p.add_argument("--perspective-max", type=float, default=0.08)
    p.add_argument("--brightness", type=float, default=0.25); p.add_argument("--contrast", type=float, default=0.25)
    p.add_argument("--clahe-min", type=float, default=2.0); p.add_argument("--clahe-max", type=float, default=3.0)
    p.add_argument("--blur-max", type=int, default=5); p.add_argument("--noise-min", type=float, default=0.01)
    p.add_argument("--noise-max", type=float, default=0.04); p.add_argument("--gamma-min", type=int, default=75)
    p.add_argument("--gamma-max", type=int, default=125); p.add_argument("--p-geometry", type=float, default=1.0)
    p.add_argument("--p-photometric", type=float, default=0.8)
    args = p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed)
    root, out = args.input_dir.resolve(), args.output_dir.resolve()
    if root == out or root in out.parents:
        p.error("--output-dir debe estar fuera del dataset de entrada")
    if out.exists():
        if not args.overwrite:
            p.error(f"ya existe {out}; usa --overwrite para reemplazarlo")
        shutil.rmtree(out)
    cfg_path = root / "data.yaml"
    cfg = yaml.safe_load(cfg_path.read_text()) or {}
    output_splits, manifest, preview_count = {}, [], 0
    for split, key in (("train", "train"), ("valid", "val"), ("test", "test")):
        source_value = cfg.get(key, cfg.get("valid") if split == "valid" else None)
        if not source_value:
            continue
        src_images = image_dir(root, cfg, str(source_value))
        src_labels = src_images.parent / "labels"
        dst_images, dst_labels = out / split / "images", out / split / "labels"
        dst_images.mkdir(parents=True, exist_ok=True); dst_labels.mkdir(parents=True, exist_ok=True)
        output_splits[split] = f"{split}/images"
        for image_path in sorted(x for x in src_images.rglob("*") if x.suffix.lower() in MODEL_EXTS):
            rel = image_path.relative_to(src_images)
            label_path = src_labels / rel.with_suffix(".txt")
            if split != "train":
                target = dst_images / rel; target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(image_path, target)
                if label_path.exists():
                    lp = dst_labels / rel.with_suffix(".txt"); lp.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(label_path, lp)
                continue
            with Image.open(image_path) as im:
                image = im.convert("RGB")
            boxes, box_cls, polygons, poly_cls, passthrough = read_labels(label_path)
            # El padding reflectivo evita bordes negros; la máscara permite limpiar el área exterior al recortar.
            source = np.asarray(image)
            pad_x, pad_y = int(image.width * 1.25), int(image.height * 1.25)
            canvas = cv2.copyMakeBorder(source, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REFLECT_101)
            mask = np.zeros(canvas.shape[:2], dtype=np.uint8)
            mask[pad_y:pad_y+image.height, pad_x:pad_x+image.width] = 255
            bg = background_color(source)
            bboxes = [[b[0]*image.width+pad_x, b[1]*image.height+pad_y,
                       b[2]*image.width+pad_x, b[3]*image.height+pad_y] for b in boxes]
            keypoints, point_ids = [], []
            for i, poly in enumerate(polygons):
                for j, (x, y) in enumerate(poly):
                    keypoints.append((float(x)*image.width+pad_x, float(y)*image.height+pad_y))
                    point_ids.append(i*100000+j)
            keypoints.extend([(pad_x, pad_y), (pad_x+image.width, pad_y),
                              (pad_x+image.width, pad_y+image.height), (pad_x, pad_y+image.height)])
            point_ids.extend([-1, -2, -3, -4])
            original_target = dst_images / rel; original_target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image_path, original_target)
            if label_path.exists():
                lp = dst_labels / rel.with_suffix(".txt"); lp.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(label_path, lp)
            for copy_idx in range(args.copies):
                seed = args.seed + copy_idx + (len(manifest) * 997)
                geo, photo = transform_list(args.profile, args, seed)
                if geo:
                    res = geo(image=canvas, mask=mask, bboxes=bboxes, bbox_classes=box_cls,
                              keypoints=keypoints, point_ids=point_ids)
                else:
                    res = {"image": canvas, "mask": mask, "bboxes": bboxes, "bbox_classes": box_cls,
                           "keypoints": keypoints, "point_ids": point_ids}
                aug_image, aug_boxes, new_polys, crop = crop_augmented(res, polygons, poly_cls, image.size, bg)
                if photo:
                    aug_image = photo(image=aug_image)["image"]
                oh, ow = aug_image.shape[:2]
                out_rows = []
                for box, cls in zip(aug_boxes, res["bbox_classes"]):
                    x1, y1, x2, y2 = np.asarray(box) / [ow, oh, ow, oh]
                    out_rows.append(f"{int(cls)} {(x1+x2)/2:.8f} {(y1+y2)/2:.8f} {x2-x1:.8f} {y2-y1:.8f}")
                for poly, cls in zip(new_polys, poly_cls):
                    if len(poly) >= 3:
                        out_rows.append(str(cls) + " " + " ".join(f"{v:.8f}" for xy in poly for v in xy))
                out_rows.extend(passthrough)
                stem = f"{rel.stem}__aug{copy_idx+1}"
                target = dst_images / rel.parent / f"{stem}{image_path.suffix.lower()}"
                target.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(aug_image).save(target)
                if out_rows:
                    lp = dst_labels / rel.parent / f"{stem}.txt"; lp.parent.mkdir(parents=True, exist_ok=True)
                    lp.write_text("\n".join(out_rows) + "\n")
                manifest.append({"split": split, "source": rel.as_posix(), "augmented": target.relative_to(out).as_posix(), "profile": args.profile, "seed": seed})
                if preview_count < args.preview:
                    preview_boxes = [[b[0]/ow, b[1]/oh, b[2]/ow, b[3]/oh] for b in aug_boxes]
                    result = {"image": aug_image, "polygons": new_polys,
                              "polygon_classes": poly_cls, "bboxes": preview_boxes,
                              "bbox_classes": res["bbox_classes"]}
                    make_preview(image, result, polygons, poly_cls, boxes, box_cls,
                                 out / "previews" / f"{stem}_preview.jpg")
                    preview_count += 1
    new_cfg = dict(cfg)
    new_cfg.update(path=".", train=output_splits.get("train", "train/images"), val=output_splits.get("valid", "valid/images"))
    if "test" in output_splits:
        new_cfg["test"] = output_splits["test"]
    (out / "data.yaml").write_text(yaml.safe_dump(new_cfg, sort_keys=False, allow_unicode=True))
    (out / "augmentation_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

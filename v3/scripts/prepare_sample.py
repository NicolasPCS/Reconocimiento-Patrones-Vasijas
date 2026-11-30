#!/usr/bin/env python3
"""Crea una muestra balanceada, copiando imágenes sin alterar las fuentes."""
import argparse
import csv
import hashlib
import json
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def identity(path):
    match = re.match(r"^(.+?)_([A-H])(?:_|$)", path.stem)
    return (match.group(1), match.group(2)) if match else (path.stem, "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Ruta al dataset de imágenes")
    args = parser.parse_args()
    root = args.dataset.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"No existe la carpeta del dataset: {root}")
    material = root.name
    out = ROOT / "data" / "samples" / material
    out.mkdir(parents=True, exist_ok=True)
    seen_hashes, duplicate_rows, manifest_rows = {}, [], []
    rng = random.Random(42)
    candidates = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
                        and not any(part.lower() in {"preview", "previews", "plots"} for part in p.parts)
                        and not re.search(r"__aug\d+", p.stem, re.IGNORECASE))
    groups = defaultdict(list)
    for path in candidates:
        digest = sha256(path)
        if digest in seen_hashes:
            duplicate_rows.append({"path": str(path), "materiality": material,
                                   "duplicate_of": seen_hashes[digest], "sha256": digest})
            continue
        seen_hashes[digest] = str(path)
        artifact_id, view = identity(path)
        groups[artifact_id].append((path, view, digest))

    group_items = list(groups.items())
    rng.shuffle(group_items)
    selected = []
    for _, items in group_items:
        rng.shuffle(items)
        selected.extend(items[:1])
    selected = selected[:100]
    for path, view, digest in selected:
        artifact_id, _ = identity(path)
        relative = path.relative_to(root).as_posix()
        image_id = f"{material}:{relative}"
        copied_path = out / "images" / relative
        copied_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, copied_path)
        manifest_rows.append({"image_id": image_id, "materiality": material,
                              "artifact_id": artifact_id, "view": view,
                              "path": str(copied_path), "source_path": str(path),
                              "source_relative_path": relative,
                              "sha256": digest, "motif": ""})

    manifest_rows.sort(key=lambda row: (row["materiality"], row["image_id"]))
    for filename, rows, fields in [
        ("manifest.csv", manifest_rows, ["image_id", "materiality", "artifact_id", "view", "path", "source_path",
                                         "source_relative_path", "sha256", "motif"]),
        ("excluded_duplicates.csv", duplicate_rows, ["path", "materiality", "duplicate_of", "sha256"]),
    ]:
        with (out / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    counts = defaultdict(int)
    for row in manifest_rows:
        counts[row["materiality"]] += 1
    with (out / "sample_counts.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["materiality", "images"])
        writer.writerows(sorted(counts.items()))
    config = {"dataset": str(root), "materiality": material,
              "max_images": 100, "views_per_artifact": 1, "seed": 42,
              "selected_images": len(manifest_rows), "selection": "random artifact-balanced; SHA-256 deduplication",
              "output": str(out), "image_copy": "images/<source-relative-path>"}
    (out / "sample_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    print(f"Muestra: {len(manifest_rows)} imágenes en {out / 'manifest.csv'}")
    for material, count in sorted(counts.items()):
        print(f"  {material}: {count}")


if __name__ == "__main__":
    main()

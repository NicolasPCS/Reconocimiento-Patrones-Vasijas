#!/usr/bin/env python3
"""Compara imágenes completas de cerámica, arte rupestre y geoglifos con DINOv2/CLIP."""
import argparse
import csv
import hashlib
import json
import random
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from run_pretrained_retrieval import (
    MODEL_IDS,
    choose_pairs,
    embed,
    make_contact_sheet,
    nearest_neighbors,
    read_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
ARTE_DERIVED = re.compile(r"_(?:lds|ybg|ybl|ywe|crgb|labi|yrd|lre|yre)$", re.I)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_balanced(candidates, materiality, maximum, rng, hash_owner):
    groups = defaultdict(list)
    duplicates = []
    for path, artifact_id, view in candidates:
        digest = sha256(path)
        if digest in hash_owner:
            duplicates.append({"materiality": materiality, "path": str(path),
                               "duplicate_of": hash_owner[digest], "sha256": digest})
            continue
        hash_owner[digest] = str(path)
        groups[artifact_id].append((path, view, digest))
    group_items = list(groups.items())
    rng.shuffle(group_items)
    selected = []
    for artifact_id, items in group_items:
        rng.shuffle(items)
        path, view, digest = items[0]
        selected.append({"image_id": f"{materiality}:{path.name}", "materiality": materiality,
                         "artifact_id": artifact_id, "view": view, "path": str(path),
                         "source_path": str(path), "source_relative_path": path.name,
                         "sha256": digest, "motif": ""})
    return selected[:maximum], duplicates


def filesystem_candidates(root, materiality):
    candidates = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS):
        if any(part.lower() in {"previews", "preview", "plots"} for part in path.parts):
            continue
        if re.search(r"__aug\d+", path.stem, re.I):
            continue
        stem = path.stem
        if materiality == "arte_rupestre":
            if ARTE_DERIVED.search(stem):
                continue
            artifact_id = re.sub(r"\s+\(\d+\)$", "", stem)
            view = ""
        else:
            artifact_id = re.sub(r"_unprocessed$", "", stem, flags=re.I)
            view = ""
        candidates.append((path, artifact_id, view))
    return candidates


def read_ceramics(manifest_path, maximum, rng):
    rows = read_manifest(manifest_path)
    groups = defaultdict(list)
    for row in rows:
        groups[row.get("artifact_id") or row["image_id"]].append(row)
    items = list(groups.items())
    rng.shuffle(items)
    selected = []
    for _, group in items:
        rng.shuffle(group)
        row = dict(group[0])
        row["materiality"] = "ceramica"
        row["image_id"] = f"ceramica:{row['image_id']}"
        selected.append(row)
    return selected[:maximum]


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arte-rupestre", type=Path, default=ROOT / "data/Arte_Rupestre")
    parser.add_argument("--eaa-geoglifos", type=Path,
                        default=ROOT / "data/EAA_geoglifos_crops_por_poligono")
    parser.add_argument("--ceramics-manifest", type=Path,
                        default=ROOT / "data/samples/no_color_crop_vessels/manifest.csv")
    parser.add_argument("--max-per-dataset", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:N o índice GPU")
    parser.add_argument("--models", nargs="+", choices=tuple(MODEL_IDS), default=list(MODEL_IDS))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if min(args.max_per_dataset, args.top_k, args.batch_size) < 1:
        parser.error("--max-per-dataset, --top-k y --batch-size deben ser positivos")

    import torch
    rng, hash_owner = random.Random(args.seed), {}
    arte_root, eaa_root = args.arte_rupestre.expanduser().resolve(), args.eaa_geoglifos.expanduser().resolve()
    ceramics_manifest = args.ceramics_manifest.expanduser().resolve()
    for path in (arte_root, eaa_root, ceramics_manifest):
        if not path.exists():
            parser.error(f"No existe la entrada: {path}")

    rows, duplicate_rows = [], []
    for root, name in ((arte_root, "arte_rupestre"), (eaa_root, "eaa_geoglifos")):
        selected, duplicates = select_balanced(
            filesystem_candidates(root, name), name, args.max_per_dataset, rng, hash_owner)
        rows.extend(selected)
        duplicate_rows.extend(duplicates)

    ceramics = read_ceramics(ceramics_manifest, args.max_per_dataset, rng)
    unique_ceramics = []
    for row in ceramics:
        digest = row.get("sha256") or sha256(Path(row["path"]))
        if digest in hash_owner:
            duplicate_rows.append({"materiality": "ceramica", "path": row["path"],
                                   "duplicate_of": hash_owner[digest], "sha256": digest})
            continue
        hash_owner[digest] = row["path"]
        row["sha256"] = digest
        unique_ceramics.append(row)
    rows.extend(unique_ceramics)
    if not rows:
        raise ValueError("No se seleccionaron imágenes para comparar")

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device.isdigit():
        device = f"cuda:{device}"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Se pidió CUDA pero PyTorch no detecta una GPU")
    out = args.output_dir or ROOT / "experiments/full_image_retrieval" / datetime.now().strftime("%Y%m%d_%H%M%S")
    if not out.is_absolute():
        out = (ROOT / out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    fields = ["image_id", "materiality", "artifact_id", "view", "path", "source_path",
              "source_relative_path", "sha256", "motif"]
    write_csv(out / "comparison_manifest.csv", rows, fields)
    write_csv(out / "excluded_duplicates.csv", duplicate_rows,
              ["materiality", "path", "duplicate_of", "sha256"])
    neighbors_all, candidates_all, summaries = [], [], []
    counts = {name: sum(row["materiality"] == name for row in rows)
              for name in sorted({row["materiality"] for row in rows})}

    for model_key in args.models:
        print(f"Calculando embeddings {model_key} en {device}; imágenes completas: {len(rows)}", flush=True)
        features = embed(rows, model_key, device, args.batch_size, image_view="full")
        np.savez_compressed(out / f"embeddings_{model_key}.npz",
                            image_ids=np.asarray([row["image_id"] for row in rows]), embeddings=features)
        neighbors = nearest_neighbors(rows, features, model_key, args.top_k)
        neighbors_all.extend(neighbors)
        chosen = choose_pairs(neighbors)
        candidates_all.extend(chosen)
        for category in counts:
            subset = [row for row in neighbors if row["query_materiality"] == category]
            same = sum(row["same_materiality"] for row in subset)
            chance = 100 * (counts[category] - 1) / max(len(rows) - 1, 1)
            observed = 100 * same / max(len(subset), 1)
            summaries.append({"model": model_key, "materiality": category,
                              "images": counts[category], "queries": len({r["query_id"] for r in subset}),
                              "top_k": args.top_k, "same_materiality_percent": observed,
                              "random_chance_percent": chance, "excess_over_random_pp": observed - chance})
        all_same = sum(row["same_materiality"] for row in neighbors)
        chance_all = 100 * sum(n * (n - 1) for n in counts.values()) / max(len(rows) * (len(rows) - 1), 1)
        observed_all = 100 * all_same / max(len(neighbors), 1)
        summaries.append({"model": model_key, "materiality": "ALL", "images": len(rows),
                          "queries": len(rows), "top_k": args.top_k,
                          "same_materiality_percent": observed_all,
                          "random_chance_percent": chance_all,
                          "excess_over_random_pp": observed_all - chance_all})
        for category, suffix in (("cross_materiality_candidate", "cross_materiality"),
                                 ("same_materiality_candidate", "same_materiality")):
            make_contact_sheet([r for r in chosen if r["review_category"] == category],
                               out / f"examples_{model_key}_{suffix}.jpg", category)
        del features

    write_csv(out / "neighbors.csv", neighbors_all, list(neighbors_all[0]))
    write_csv(out / "same_materiality_summary.csv", summaries, list(summaries[0]))
    write_csv(out / "candidate_pairs_for_review.csv", candidates_all, list(candidates_all[0]))
    config = {"inputs": {"arte_rupestre": str(arte_root), "eaa_geoglifos": str(eaa_root),
                         "ceramics_manifest": str(ceramics_manifest)},
              "selected_images_by_materiality": counts, "models": {m: MODEL_IDS[m] for m in args.models},
              "image_view": "full image; no center crop", "max_per_dataset": args.max_per_dataset,
              "selection": "seeded artifact-balanced sampling; exclude exact SHA-256 duplicates",
              "seed": args.seed, "top_k": args.top_k, "batch_size": args.batch_size,
              "device": device, "similarity": "cosine similarity of L2-normalized pretrained embeddings"}
    (out / "run_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    print(f"Resultados guardados en {out}", flush=True)


if __name__ == "__main__":
    main()

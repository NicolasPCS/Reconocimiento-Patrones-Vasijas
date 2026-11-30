#!/usr/bin/env python3
"""Compara vecinos de la foto completa y del cuadrante central 3x3."""
import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from run_pretrained_retrieval import (
    MODEL_IDS,
    ROOT,
    choose_pairs,
    embed,
    make_contact_sheet,
    nearest_neighbors,
    read_manifest,
)


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:N o índice GPU")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--models", nargs="+", choices=tuple(MODEL_IDS), default=list(MODEL_IDS))
    args = parser.parse_args()
    if args.top_k < 1 or args.batch_size < 1:
        parser.error("--top-k y --batch-size deben ser positivos")

    manifest = args.manifest.expanduser().resolve()
    rows = read_manifest(manifest)
    import torch

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device.isdigit():
        device = f"cuda:{device}"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Se pidió CUDA pero PyTorch no detecta una GPU")
    out = args.output_dir or ROOT / "experiments/center_crop_retrieval" / manifest.parent.name / datetime.now().strftime("%Y%m%d_%H%M%S")
    if not out.is_absolute():
        out = (ROOT / out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    neighbor_rows, shift_rows, summary_rows, candidate_rows = [], [], [], []
    for model_key in args.models:
        model_neighbors = {}
        for image_view in ("full", "center"):
            print(f"Embeddings {model_key} | {image_view} ({MODEL_IDS[model_key]})", flush=True)
            features = embed(rows, model_key, device, args.batch_size, image_view=image_view)
            np.savez_compressed(out / f"embeddings_{model_key}_{image_view}.npz",
                                image_ids=np.asarray([row["image_id"] for row in rows]), embeddings=features)
            neighbors = nearest_neighbors(rows, features, model_key, args.top_k)
            for row in neighbors:
                row["image_view"] = image_view
            model_neighbors[image_view] = neighbors
            neighbor_rows.extend(neighbors)
            del features

        full_by_query = defaultdict(list)
        center_by_query = defaultdict(list)
        for row in model_neighbors["full"]:
            full_by_query[row["query_id"]].append(row)
        for row in model_neighbors["center"]:
            center_by_query[row["query_id"]].append(row)
        for query in rows:
            full = full_by_query[query["image_id"]]
            center = center_by_query[query["image_id"]]
            full_ids = [row["neighbor_id"] for row in full]
            center_ids = [row["neighbor_id"] for row in center]
            full_top, center_top = full[0] if full else {}, center[0] if center else {}
            union = set(full_ids) | set(center_ids)
            shift_rows.append({
                "model": model_key, "query_id": query["image_id"], "query_path": query["path"],
                "full_top1_neighbor": full_top.get("neighbor_id", ""),
                "full_top1_path": full_top.get("neighbor_path", ""),
                "full_top1_similarity": full_top.get("cosine_similarity", ""),
                "center_top1_neighbor": center_top.get("neighbor_id", ""),
                "center_top1_path": center_top.get("neighbor_path", ""),
                "center_top1_similarity": center_top.get("cosine_similarity", ""),
                "top1_changed": full_top.get("neighbor_id") != center_top.get("neighbor_id"),
                "top_k_neighbor_jaccard": len(set(full_ids) & set(center_ids)) / len(union) if union else 1.0,
            })

        for image_view in ("full", "center"):
            neighbors = model_neighbors[image_view]
            material_counts = {label: sum(row["materiality"] == label for row in rows)
                               for label in sorted({row["materiality"] for row in rows})}
            for label, count in material_counts.items():
                subset = [row for row in neighbors if row["query_materiality"] == label]
                same = sum(row["same_materiality"] for row in subset)
                observed = 100 * same / max(len(subset), 1)
                expected = 100 * (count - 1) / max(len(rows) - 1, 1)
                summary_rows.append({"model": model_key, "image_view": image_view,
                    "query_materiality": label, "sample_images": count, "top_k": args.top_k,
                    "neighbor_count": len(subset), "same_materiality_neighbors": same,
                    "same_materiality_percent": observed, "random_chance_percent": expected,
                    "excess_over_random_pp": observed - expected})
            chosen = choose_pairs(neighbors)
            if image_view == "center":
                candidate_rows.extend(chosen)
                for category, suffix in (("same_materiality_candidate", "same_materiality"),
                                         ("cross_materiality_candidate", "cross_materiality")):
                    pairs = [row for row in chosen if row["review_category"] == category]
                    make_contact_sheet(pairs, out / f"examples_{model_key}_center_{suffix}.jpg",
                                       category, center_only=True)

    comparison = []
    for model_key in args.models:
        subset = [row for row in shift_rows if row["model"] == model_key]
        comparison.append({"model": model_key, "images": len(subset),
                           "top1_neighbor_changed_percent": 100 * np.mean([r["top1_changed"] for r in subset]) if subset else 0,
                           "mean_top_k_neighbor_jaccard": float(np.mean([r["top_k_neighbor_jaccard"] for r in subset])) if subset else 0})

    write_csv(out / "neighbors_full_and_center.csv", neighbor_rows)
    write_csv(out / "neighbor_shift_by_image.csv", shift_rows)
    write_csv(out / "neighbor_shift_summary.csv", comparison)
    write_csv(out / "same_materiality_summary.csv", summary_rows)
    write_csv(out / "center_candidate_pairs.csv", candidate_rows)
    config = {"manifest": str(manifest), "image_count": len(rows),
              "center_crop": "middle cell of an equal 3x3 grid; integer boundaries floor(W/3), floor(2W/3), same for H",
              "representations": ["full", "center"], "models": {key: MODEL_IDS[key] for key in args.models},
              "top_k": args.top_k, "batch_size": args.batch_size, "device": device,
              "interpretation": "Embedding-neighbor change under a center crop; not an explicit attention map."}
    (out / "run_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    print(f"Resultados guardados en {out}", flush=True)


if __name__ == "__main__":
    main()

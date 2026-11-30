#!/usr/bin/env python3
"""Compara vecinos visuales con DINOv2 y CLIP, sin ajuste fino."""
import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
MODEL_IDS = {"dinov2": "facebook/dinov2-base", "clip": "openai/clip-vit-base-patch32"}


def read_manifest(path):
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError("El manifiesto no contiene imágenes para comparar")
    missing = [row["path"] for row in rows if not Path(row["path"]).is_file()]
    if missing:
        raise FileNotFoundError(f"No existe imagen del manifiesto: {missing[0]}")
    return rows


def center_tile(image):
    width, height = image.size
    x1, y1 = width // 3, height // 3
    x2, y2 = max(x1 + 1, 2 * width // 3), max(y1 + 1, 2 * height // 3)
    return image.crop((x1, y1, min(x2, width), min(y2, height)))


def image_batches(rows, batch_size, image_view="full"):
    for start in range(0, len(rows), batch_size):
        batch_rows, images = rows[start:start + batch_size], []
        for row in batch_rows:
            with Image.open(row["path"]) as image:
                image = image.convert("RGB")
                images.append(center_tile(image) if image_view == "center" else image)
        yield batch_rows, images


def embed(rows, model_key, device, batch_size, image_view="full"):
    import torch
    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor
    model_id = MODEL_IDS[model_key]
    if model_key == "dinov2":
        processor = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id).to(device).eval()
    else:
        processor = CLIPProcessor.from_pretrained(model_id)
        model = CLIPModel.from_pretrained(model_id).to(device).eval()
    vectors = []
    with torch.inference_mode():
        for batch_rows, images in image_batches(rows, batch_size, image_view):
            inputs = processor(images=images, return_tensors="pt")
            inputs = {key: value.to(device) for key, value in inputs.items() if torch.is_tensor(value)}
            if model_key == "dinov2":
                feature = model(**inputs).last_hidden_state[:, 0]
            else:
                feature = model.get_image_features(pixel_values=inputs["pixel_values"])
            feature = torch.nn.functional.normalize(feature.float(), dim=-1)
            vectors.append(feature.cpu().numpy())
            print(f"  {model_key}: {min(len(vectors) * batch_size, len(rows))}/{len(rows)}", flush=True)
    del model
    return np.concatenate(vectors, axis=0)


def nearest_neighbors(rows, features, model_key, top_k):
    similarities = features @ features.T
    result = []
    for i, query in enumerate(rows):
        similarities[i, i] = -np.inf
        indices = np.argsort(similarities[i])[::-1][:min(top_k, len(rows) - 1)]
        for rank, j in enumerate(indices, 1):
            neighbor = rows[int(j)]
            result.append({"model": model_key, "query_id": query["image_id"],
                "query_materiality": query["materiality"], "query_artifact_id": query.get("artifact_id", ""),
                "query_path": query["path"], "rank": rank, "neighbor_id": neighbor["image_id"],
                "neighbor_materiality": neighbor["materiality"],
                "neighbor_artifact_id": neighbor.get("artifact_id", ""), "neighbor_path": neighbor["path"],
                "cosine_similarity": float(similarities[i, j]),
                "same_materiality": query["materiality"] == neighbor["materiality"],
                "query_motif": query.get("motif", ""), "neighbor_motif": neighbor.get("motif", "")})
    return result


def choose_pairs(neighbors, max_pairs=10):
    chosen, used, seen_pairs = [], defaultdict(int), set()
    for row in sorted(neighbors, key=lambda item: item["cosine_similarity"], reverse=True):
        category = "same_materiality_candidate" if row["same_materiality"] else "cross_materiality_candidate"
        pair = tuple(sorted((row["query_id"], row["neighbor_id"])))
        if used[category] >= max_pairs or pair in seen_pairs:
            continue
        used[category] = used.get(category, 0) + 1
        chosen.append({**row, "review_category": category,
                       "interpretation": "Candidato para revisión humana; no es una etiqueta de acierto/error"})
        seen_pairs.add(pair)
    return chosen


def make_contact_sheet(rows, output, title, center_only=False):
    if not rows:
        return
    card_w, card_h, thumb_w, thumb_h = 560, 228, 270, 170
    per_row = 2
    sheet = Image.new("RGB", (card_w * per_row, card_h * ((len(rows) + per_row - 1) // per_row)), "white")
    draw = ImageDraw.Draw(sheet)
    for index, row in enumerate(rows):
        x, y = (index % per_row) * card_w, (index // per_row) * card_h
        for col, key in enumerate(("query_path", "neighbor_path")):
            with Image.open(row[key]) as image:
                thumb = image.convert("RGB")
                if center_only:
                    thumb = center_tile(thumb)
                thumb.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
                px = x + col * (card_w // 2) + (card_w // 2 - thumb.width) // 2
                py = y + 28 + (thumb_h - thumb.height) // 2
                sheet.paste(thumb, (px, py))
        left = f"{row['query_materiality']} | {Path(row['query_path']).name}"
        right = f"{row['neighbor_materiality']} | {Path(row['neighbor_path']).name}"
        draw.text((x + 6, y + 5), f"{row['review_category']}  sim={row['cosine_similarity']:.3f}", fill="black")
        draw.text((x + 6, y + card_h - 24), left[:75], fill="black")
        draw.text((x + card_w // 2 + 6, y + card_h - 24), right[:75], fill="black")
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=92)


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
    import torch
    manifest_path = args.manifest.expanduser().resolve()
    rows = read_manifest(manifest_path)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device.isdigit():
        device = f"cuda:{device}"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Se pidió CUDA pero PyTorch no detecta una GPU")
    out = args.output_dir or ROOT / "experiments/retrieval_baseline" / manifest_path.parent.name / datetime.now().strftime("%Y%m%d_%H%M%S")
    if not out.is_absolute():
        out = (ROOT / out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    neighbor_rows, candidate_rows, summary_rows = [], [], []
    for model_key in args.models:
        print(f"Calculando embeddings {model_key} ({MODEL_IDS[model_key]}) en {device}", flush=True)
        features = embed(rows, model_key, device, args.batch_size)
        np.savez_compressed(out / f"embeddings_{model_key}.npz",
                            image_ids=np.asarray([row["image_id"] for row in rows]), embeddings=features)
        neighbors = nearest_neighbors(rows, features, model_key, args.top_k)
        neighbor_rows.extend(neighbors)
        chosen = choose_pairs(neighbors)
        candidate_rows.extend(chosen)
        material_counts = {category: sum(row["materiality"] == category for row in rows)
                           for category in sorted({row["materiality"] for row in rows})}
        materiality_count = len(material_counts)
        comparison_scope = "within_materiality_only" if materiality_count == 1 else "cross_materiality_comparison"
        for category in material_counts:
            query_rows = [row for row in neighbors if row["query_materiality"] == category]
            same = sum(row["same_materiality"] for row in query_rows)
            observed = 100 * same / max(len(query_rows), 1)
            expected = 100 * (material_counts[category] - 1) / max(len(rows) - 1, 1)
            summary_rows.append({"model": model_key, "query_materiality": category,
                "sample_images": material_counts[category],
                "materiality_count": materiality_count, "comparison_scope": comparison_scope,
                "queries": len({row["query_id"] for row in query_rows}), "top_k": args.top_k,
                "neighbor_count": len(query_rows), "same_materiality_neighbors": same,
                "same_materiality_percent": observed, "random_chance_percent": expected,
                "excess_over_random_pp": observed - expected,
                "enrichment_over_random": observed / expected if expected else ""})
        all_same = sum(row["same_materiality"] for row in neighbors)
        expected_all = 100 * sum(n * (n - 1) for n in material_counts.values()) / max(len(rows) * (len(rows) - 1), 1)
        observed_all = 100 * all_same / max(len(neighbors), 1)
        summary_rows.append({"model": model_key, "query_materiality": "ALL",
            "sample_images": len(rows), "queries": len(rows), "top_k": args.top_k,
            "materiality_count": materiality_count, "comparison_scope": comparison_scope,
            "neighbor_count": len(neighbors), "same_materiality_neighbors": all_same,
            "same_materiality_percent": observed_all, "random_chance_percent": expected_all,
            "excess_over_random_pp": observed_all - expected_all,
            "enrichment_over_random": observed_all / expected_all if expected_all else ""})
        for category, suffix in [("cross_materiality_candidate", "cross_materiality"),
                                 ("same_materiality_candidate", "same_materiality")]:
            selected = [row for row in chosen if row["review_category"] == category]
            make_contact_sheet(selected, out / f"examples_{model_key}_{suffix}.jpg", category)
        del features

    def write_csv(name, data):
        if data:
            with (out / name).open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
    write_csv("neighbors.csv", neighbor_rows)
    write_csv("same_materiality_summary.csv", summary_rows)
    write_csv("candidate_pairs_for_review.csv", candidate_rows)
    config = {"manifest": str(manifest_path), "image_count": len(rows), "materialities": sorted(
        {row["materiality"] for row in rows}), "models": {key: MODEL_IDS[key] for key in args.models},
        "comparison_scope": ("within_materiality_only" if len({row["materiality"] for row in rows}) == 1
                             else "cross_materiality_comparison"),
        "top_k": args.top_k, "batch_size": args.batch_size, "device": device,
        "similarity": "cosine similarity of L2-normalized pretrained image embeddings"}
    (out / "run_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    print(f"Resultados guardados en {out}")


if __name__ == "__main__":
    main()

from pathlib import Path
import argparse, csv, hashlib, json, sys
import yaml

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PROJECT_ROOT = Path(__file__).resolve().parents[1]

def die(msg):
    print(f"ERROR: {msg}", file=sys.stderr); raise SystemExit(1)

def load_cfg(root):
    p = root / "data.yaml"
    if not p.is_file(): die(f"no existe data.yaml: {p}")
    with p.open() as f: return yaml.safe_load(f) or {}

def names_map(cfg):
    names = cfg.get("names", {})
    if isinstance(names, list): return {i: str(v) for i, v in enumerate(names)}
    if isinstance(names, dict): return {int(k): str(v) for k, v in names.items()}
    return {}

def split_dir(root, cfg, split):
    key = "val" if split == "valid" and "valid" not in cfg and "val" in cfg else split
    raw = cfg.get(key)
    if raw is None:
        p = root / split / "images"; return p if p.is_dir() else None
    p = Path(raw)
    if p.is_absolute(): return p
    tail = Path(*p.parts[1:]) if p.parts and p.parts[0] == ".." else p
    # Roboflow a veces deja rutas relativas al YAML o al contenedor del export.
    candidates = [root / p, root / tail, root.parent / tail, root.parent.parent / tail]
    return next((c for c in candidates if c.is_dir()), candidates[0])

def label_dir(img_dir):
    return img_dir.parent / "labels" if img_dir.name == "images" else img_dir

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""): h.update(chunk)
    return h.hexdigest()

def parse(parts):
    if len(parts) < 5: return None, "menos de 5 columnas"
    try:
        cls = int(float(parts[0])); vals = [float(x) for x in parts[1:]]
    except ValueError:
        return None, "valor no numerico"
    if len(vals) == 4:
        x, y, w, h = vals
        ok = 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1
        return cls, None if ok else "bbox fuera de rango"
    if len(vals) >= 6 and len(vals) % 2 == 0:
        xs, ys = vals[0::2], vals[1::2]
        if any(v < 0 or v > 1 for v in vals): return cls, "poligono fuera de rango"
        return cls, None if max(xs) > min(xs) and max(ys) > min(ys) else "poligono sin area"
    return cls, "formato YOLO invalido"

def audit(root, out):
    cfg = load_cfg(root); names = names_map(cfg); counts = {}; hashes = {}
    summary = {"splits": {}, "invalid_boxes": [], "duplicate_sha256_between_splits": []}
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "valid", "test"):
        img_dir = split_dir(root, cfg, split)
        if img_dir is None: continue
        if not img_dir.is_dir(): die(f"no existe carpeta de imagenes para {split}: {img_dir}")
        lab_dir = label_dir(img_dir)
        if not lab_dir.is_dir(): die(f"no existe carpeta de etiquetas para {split}: {lab_dir}")
        images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
        labels = {p.stem: p for p in lab_dir.glob("*.txt")}
        seen, boxes, missing = set(), 0, 0
        for img in images:
            seen.add(img.stem); hashes.setdefault(sha256(img), []).append({"split": split, "image": str(img)})
            lab = labels.get(img.stem)
            if lab is None: missing += 1; continue
            with lab.open() as f:
                for line_no, line in enumerate(f, 1):
                    parts = line.strip().split()
                    if not parts: continue
                    cls, err = parse(parts)
                    if err:
                        summary["invalid_boxes"].append({"split": split, "label": str(lab), "line": line_no, "error": err})
                    else:
                        boxes += 1; counts[(split, int(cls))] = counts.get((split, int(cls)), 0) + 1
        summary["splits"][split] = {"images": len(images), "boxes": boxes,
            "classes": len({c for s, c in counts if s == split}),
            "missing_labels": missing, "orphan_labels": len(set(labels) - seen)}
    for digest, items in hashes.items():
        if len({x["split"] for x in items}) > 1:
            summary["duplicate_sha256_between_splits"].append({"sha256": digest, "images": items})
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    with (out / "class_counts.csv").open("w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["split", "class_id", "class_name", "boxes"])
        for split, cls in sorted(counts): wr.writerow([split, cls, names.get(cls, ""), counts[(split, cls)]])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export_root", type=Path)
    ap.add_argument("out_dir", type=Path, nargs="?")
    ap.add_argument("--exp-name", default=None)
    a = ap.parse_args()
    exp_name = a.exp_name or Path(__file__).stem
    out_dir = a.out_dir or PROJECT_ROOT / "experiments" / exp_name
    audit(a.export_root, out_dir)

if __name__ == "__main__": main()

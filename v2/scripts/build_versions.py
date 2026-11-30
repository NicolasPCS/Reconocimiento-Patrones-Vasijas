from pathlib import Path
import argparse, csv, hashlib, json, os, shutil, sys, urllib.error, urllib.request
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "experiments" / Path(__file__).stem
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DROP = {"drop", "remove", "exclude", "ignore", "eliminar"}

def die(msg):
    print(f"ERROR: {msg}", file=sys.stderr); raise SystemExit(1)

def read_yaml(path):
    if not path.is_file(): die(f"no existe data.yaml: {path}")
    with path.open() as f: return yaml.safe_load(f) or {}

def names_map(cfg):
    names = cfg.get("names", {})
    if isinstance(names, list): return {i: str(v) for i, v in enumerate(names)}
    if isinstance(names, dict): return {int(k): str(v) for k, v in names.items()}
    die("data.yaml no contiene names valido")

def split_dir(root, cfg, split):
    key = "val" if split == "valid" and "valid" not in cfg and "val" in cfg else split
    raw = cfg.get(key)
    if raw is None:
        p = root / split / "images"; return p if p.is_dir() else None
    p = Path(raw)
    if p.is_absolute(): return p
    tail = Path(*p.parts[1:]) if p.parts and p.parts[0] == ".." else p
    cands = [root / p, root / tail, root.parent / tail, root.parent.parent / tail]
    return next((c for c in cands if c.is_dir()), cands[0])

def label_dir(img_dir):
    return img_dir.parent / "labels" if img_dir.name == "images" else img_dir

def parse_splits(text):
    out = []
    for s in text.split(","):
        s = s.strip().lower()
        if s: out.append("valid" if s in {"val", "valid", "validation"} else s)
    bad = [s for s in out if s not in {"train", "valid", "test"}]
    if bad: die(f"splits invalidos: {bad}")
    return out

def read_ontology(path, mode):
    if not path.is_file(): die(f"no existe ontology CSV: {path}")
    rows = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            name = (r.get("original_name") or "").strip()
            if not name: continue
            fam = (r.get("family") or "").strip(); morph = (r.get("morphology_candidate") or "").strip()
            color = (r.get("color_candidate") or "").strip(); decision = (r.get("decision") or "").strip().lower()
            if decision in DROP: target = ""
            elif mode == "original": target = name
            elif mode == "no_color": target = "_".join(x for x in (fam, morph) if x)
            else: target = "_".join(x for x in (fam, morph, color) if x)
            rows[name] = {"target": target, "decision": decision, "family": fam,
                          "morphology": morph, "color": color, "notes": r.get("notes", "")}
    return rows

def classify_hierarchical(names, ontology, model):
    token = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not token: die("define GOOGLE_API_KEY o GEMINI_API_KEY para --mode hierarchical")
    system = ("Eres especialista en arqueologia, iconografia prehispanica y ceramica. Reclasifica etiquetas de patrones "
        "en vasijas arqueologicas para reducir redundancias sin perder distinciones diagnosticas. Analiza cada nombre "
        "completo; separa colores aunque aparezcan en medio o al final (E_Panel_cara_rojo => morfologia panel_cara, "
        "color rojo). No infieras colores. Agrupa solo sinonimos o variaciones superficiales; conserva diferencias de "
        "motivo, composicion, posicion y tecnica que puedan ser significativas. Canoniza en minusculas, sin tildes y con "
        "guion bajo. Devuelve SOLO JSON valido con clave items; cada item debe tener original_name, family, "
        "morphology_candidate, color_candidate, decision (propose o review) y notes. No omitas ni renombres entradas.")
    selected = [n for n in names if n not in ontology or ontology[n]["target"]]
    for start in range(0, len(selected), 30):
        batch = selected[start:start + 30]
        source = [{"original_name": n, "family_candidate": ontology.get(n, {}).get("family", ""),
                   "morphology_candidate": ontology.get(n, {}).get("morphology", ""),
                   "color_candidate": ontology.get(n, {}).get("color", "")} for n in batch]
        item_schema = {"type": "OBJECT", "properties": {
            "original_name": {"type": "STRING"}, "family": {"type": "STRING"},
            "morphology_candidate": {"type": "STRING"}, "color_candidate": {"type": "STRING"},
            "decision": {"type": "STRING", "enum": ["propose", "review"]},
            "notes": {"type": "STRING"}}, "required": ["original_name", "family",
            "morphology_candidate", "color_candidate", "decision", "notes"]}
        schema = {"type": "OBJECT", "properties": {"items": {"type": "ARRAY", "items": item_schema}},
                  "required": ["items"]}
        payload = {"system_instruction": {"parts": [{"text": system}]},
            "contents": [{"parts": [{"text": json.dumps(source, ensure_ascii=False)}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json",
                                 "responseSchema": schema, "maxOutputTokens": 8192}}
        data = json.dumps(payload, ensure_ascii=False).encode()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        req = urllib.request.Request(url, data, {"x-goog-api-key": token, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as response: result = json.loads(response.read())
            content = result["candidates"][0]["content"]["parts"][0]["text"]
            items = json.loads(content)["items"]
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            die(f"Gemini HTTP {exc.code}: {detail or exc.reason}")
        except json.JSONDecodeError as exc:
            die(f"Gemini devolvio JSON invalido ({exc}); respuesta: {content[:500]}")
        except Exception as exc: die(f"fallo de Gemini al clasificar etiquetas: {exc}")
        seen = set()
        for item in items:
            name = item.get("original_name")
            if name not in batch: continue
            seen.add(name)
            fam = str(item.get("family", "")).strip(); morph = str(item.get("morphology_candidate", "")).strip()
            color = str(item.get("color_candidate", "")).strip(); decision = str(item.get("decision", "review")).lower()
            ontology[name] = {"family": fam, "morphology": morph, "color": color, "decision": decision,
                "target": "_".join(x for x in (fam, morph, color) if x), "notes": str(item.get("notes", ""))}
        if seen != set(batch) or any(not ontology[n]["target"] for n in batch):
            die("Gemini omitio clases o devolvio clasificaciones vacias")
    return ontology

def write_hierarchical_ontology(path, ontology):
    with path.open("w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["original_name", "family", "morphology_candidate", "color_candidate", "decision", "notes"])
        for name, row in sorted(ontology.items()):
            wr.writerow([name, row["family"], row["morphology"], row["color"], row["decision"], row.get("notes", "")])

def class_plan(old_names, ontology, mode):
    old_to_new, targets, mapping = {}, {}, []
    for old_id, original in sorted(old_names.items()):
        if original in ontology:
            target = ontology[original]["target"]; decision = ontology[original]["decision"]
        else:
            target = original; decision = "missing_ontology_review"
        if not target:
            mapping.append([old_id, original, "", "", mode, decision]); continue
        if target not in targets: targets[target] = len(targets)
        new_id = targets[target]; old_to_new[old_id] = new_id
        mapping.append([old_id, original, target, new_id, mode, decision])
    names = [n for n, _ in sorted(targets.items(), key=lambda x: x[1])]
    return old_to_new, names, mapping

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""): h.update(chunk)
    return h.hexdigest()

def link_or_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists(): return
    try: dst.hardlink_to(src)
    except OSError: shutil.copy2(src, dst)

def convert_label(src_label, dst_label, old_to_new):
    kept = 0; dst_label.parent.mkdir(parents=True, exist_ok=True)
    with dst_label.open("w") as out:
        if not src_label.is_file(): return 0
        with src_label.open() as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5: continue
                old_id = int(float(parts[0]))
                if old_id not in old_to_new: continue
                out.write(" ".join([str(old_to_new[old_id])] + parts[1:]) + "\n"); kept += 1
    return kept

def write_data_yaml(out, names):
    data = {"train": "train/images", "val": "valid/images", "test": "test/images", "nc": len(names), "names": names}
    with (out / "data.yaml").open("w") as f: yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)

def build(args):
    cfg = read_yaml(args.source / "data.yaml"); ontology = read_ontology(args.ontology, args.mode)
    if args.mode == "hierarchical":
        ontology = classify_hierarchical(list(names_map(cfg).values()), ontology, args.gemini_model)
        args.output.mkdir(parents=True, exist_ok=True)
        write_hierarchical_ontology(args.output / "ontology_hierarchical.csv", ontology)
    old_to_new, new_names, mapping = class_plan(names_map(cfg), ontology, args.mode)
    args.output.mkdir(parents=True, exist_ok=True); manifest = []
    for split in parse_splits(args.splits):
        img_dir = split_dir(args.source, cfg, split)
        if img_dir is None: continue
        if not img_dir.is_dir(): die(f"no existe carpeta de imagenes para {split}: {img_dir}")
        lab_dir = label_dir(img_dir)
        if not lab_dir.is_dir(): die(f"no existe carpeta de etiquetas para {split}: {lab_dir}")
        for img in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS):
            out_img = args.output / split / "images" / img.name
            out_lab = args.output / split / "labels" / f"{img.stem}.txt"
            link_or_copy(img, out_img); n = convert_label(lab_dir / f"{img.stem}.txt", out_lab, old_to_new)
            manifest.append([split, str(img), str(out_img), str(out_lab), n, sha256(img)])
    write_data_yaml(args.output, new_names)
    with (args.output / "mapping.csv").open("w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["old_id", "original_name", "target_name", "new_id", "mode", "decision"]); wr.writerows(mapping)
    with (args.output / "manifest.csv").open("w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["split", "source_image", "output_image", "output_label", "objects", "sha256"]); wr.writerows(manifest)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True); ap.add_argument("--ontology", type=Path, required=True)
    ap.add_argument("--splits", default="train,valid,test"); ap.add_argument("--output", type=Path)
    ap.add_argument("--mode", choices=["original", "no_color", "hierarchical"], required=True)
    ap.add_argument("--gemini-model", default="gemini-3.5-flash-lite")
    args = ap.parse_args()
    if args.output is None: args.output = DEFAULT_OUT / args.mode
    build(args)

if __name__ == "__main__": main()

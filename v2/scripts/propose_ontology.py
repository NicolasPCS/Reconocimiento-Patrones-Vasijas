from pathlib import Path
import argparse, csv, re, sys
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_XLSX = ROOT / "Criterios Clases Etiquetado Roboflow.xlsx"
DEFAULT_OUT = ROOT / "configs" / "ontology_draft.csv"
SHEET = "Todas las clases"
COLORS = {"negro", "blanco", "rojo", "natural"}
COMBOS = {"bicolor": 2, "tricolor": 3}

def die(msg):
    print(f"ERROR: {msg}", file=sys.stderr); raise SystemExit(1)

def norm(text):
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")

def tokens(name):
    return [t for t in norm(name).split("_") if t]

def family(name):
    low = str(name).strip().lower()
    if low.startswith("di_"): return "DI"
    for p in ("E", "P", "F", "C", "D"):
        if low.startswith(p.lower() + "_"): return p
    return ""

def class_col(ws):
    rows = list(ws.iter_rows(values_only=True))
    if not rows: die(f"hoja vacia: {SHEET}")
    header = [norm(v) for v in rows[0]]
    for key in ("original_name", "class_name", "nombre_clase", "clase", "name"):
        if key in header: return header.index(key), rows[1:]
    best = max((sum(1 for r in rows if i < len(r) and r[i] not in (None, "")), i) for i in range(ws.max_column))
    return best[1], rows

def color_suffix(ts):
    i = len(ts)
    while i > 0 and ts[i - 1] in COLORS: i -= 1
    finals = ts[i:]
    if not finals: return "", 0, "sin color final explicito"
    if i > 0 and ts[i - 1] in COMBOS:
        combo, suffix = ts[i - 1], [ts[i - 1]] + finals
        note = "" if len(finals) == COMBOS[combo] else f"{combo} espera {COMBOS[combo]} colores"
        return "_".join(suffix), len(suffix), note
    if len(finals) > 1: return "_".join(finals), len(finals), "colores multiples sin bicolor/tricolor"
    return finals[0], 1, ""

def morph(name, fam, color_len):
    ts = tokens(name)
    if fam: ts = ts[1:]
    if color_len: ts = ts[:-color_len]
    return "_".join(ts)

def read_names(xlsx):
    if not xlsx.is_file(): die(f"no existe Excel: {xlsx}")
    wb = load_workbook(xlsx, read_only=True, data_only=True)
    if SHEET not in wb.sheetnames: die(f"no existe hoja '{SHEET}' en {xlsx}")
    col, rows = class_col(wb[SHEET]); out = []
    for row in rows:
        if col < len(row) and row[col] not in (None, ""): out.append(str(row[col]).strip())
    return out

def build_rows(names):
    freq = {}
    for name in names: freq[name] = freq.get(name, 0) + 1
    rows = []
    for name, count in sorted(freq.items(), key=lambda x: (-x[1], x[0])):
        fam, ts = family(name), tokens(name)
        col, clen, note = color_suffix(ts)
        mor = morph(name, fam, clen)
        notes = []
        if not fam: notes.append("prefijo no detectado")
        if note: notes.append(note)
        if not mor: notes.append("morfologia vacia")
        rows.append([name, fam, mor, col, "review" if notes else "propose", "; ".join(notes)])
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", type=Path, default=DEFAULT_XLSX)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args(); rows = build_rows(read_names(a.xlsx)); a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["original_name", "family", "morphology_candidate", "color_candidate", "decision", "notes"]); wr.writerows(rows)

if __name__ == "__main__": main()

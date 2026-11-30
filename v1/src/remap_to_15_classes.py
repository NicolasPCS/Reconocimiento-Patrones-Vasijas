from pathlib import Path
from typing import Optional
import argparse
import csv
import shutil

import yaml


PROJECT_ROOT = Path("/home/isipiran/Reconocimiento-Patrones-Vasijas")
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "yolov11_Ceramica-Arica-1"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "yolov11_15classes"
SPLITS = ("train", "valid", "test")

NEW_CLASS_NAMES = [
    "area_field",
    "linea",
    "division",
    "vasija",
    "separador",
    "figura_antropomorfa",
    "figura_zoomorfa",
    "panel",
    "aserrado_v",
    "escalera_escalerado",
    "espiral",
    "triangulo",
    "diamante_rombo",
    "circulo",
    "linea_ondulada",
]
NEW_CLASS_TO_ID = {name: idx for idx, name in enumerate(NEW_CLASS_NAMES)}


def map_to_15_classes(class_name: str) -> Optional[str]:
    n = class_name.lower().strip()

    # Eliminar clases indeterminadas.
    if "forma_geometrica_indeterminada" in n:
        return None

    # Campos y estructura espacial.
    if n.startswith("c_"):
        if "banda" in n or "franja" in n:
            return "linea"
        if "linea_compuesta" in n:
            return "linea"
        if "area" in n or "areas" in n:
            return "area_field"
        return "area_field"

    # Division interna fusionada con division.
    if n.startswith("di_"):
        return "division"

    # Division global.
    if n.startswith("d_"):
        if "banda" in n or "franja" in n:
            return "linea"
        if "area" in n or "areas" in n:
            return "division"
        return "division"

    # Forma de vasija.
    if n.startswith("f_"):
        return "vasija"

    # Interfaces y separadores.
    if n.startswith("i_"):
        return "separador"

    # Figuras antropomorfas.
    if "antropomorfa" in n or "antropoforma" in n:
        return "figura_antropomorfa"
    
    # Figuras zoomorfas y ornitomorfas.
    if (
        "zoomorfa" in n
        or "ornitomorfa" in n
        or "lagartija" in n
        or "rana" in n
        or "camelido" in n
        or "suri" in n
        or "pinguino" in n
    ):
        return "figura_zoomorfa"

    # Composiciones: prioridad antes de motivos individuales.
    if (
        "panel" in n
        or "paneles" in n
        or "hilera" in n
        or "medallon" in n
        or "rectangulo" in n
        or "reticulado" in n
        or "reticulados" in n
        or "inciso" in n
        or "incisco" in n
        or "y_invertida" in n
    ):
        return "panel"

    # Motivos especificos.
    if "aserrado" in n or "dentada" in n or "dentado" in n:
        return "aserrado_v"

    if "escalera" in n or "escalerado" in n:
        return "escalera_escalerado"

    if "espiral" in n:
        return "espiral"

    if "triangulo" in n or "triangulos" in n:
        return "triangulo"

    if "diamante" in n or "rombo" in n or "rombos" in n:
        return "diamante_rombo"

    if "circulo" in n or "medio_circulo" in n or "punto" in n or "puntos" in n:
        return "circulo"

    if "ondulada" in n or "onduladas" in n:
        return "linea_ondulada"

    if (
        "linea" in n
        or "lineas" in n
        or "paralela" in n
        or "paralelas" in n
        or "cruz" in n
        or "herradura" in n
        or "gancho" in n
        or "ganchos" in n
        or "v_linea" in n
    ):
        return "linea"

    if "zig_zag" in n or "zigzag" in n:
        return "linea"

    return "panel"

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Remap the original Roboflow YOLO segmentation dataset to 15 coarse classes."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete the output directory if it already exists.",
    )
    return parser.parse_args()


def read_yaml(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"No existe data.yaml: {path}")
    with path.open("r") as f:
        return yaml.safe_load(f)


def normalize_original_names(raw_names) -> dict[int, str]:
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in raw_names.items()}
    if isinstance(raw_names, list):
        return {idx: str(name) for idx, name in enumerate(raw_names)}
    raise TypeError("El campo 'names' de data.yaml debe ser una lista o diccionario.")


def copy_image(source_image: Path, target_image: Path) -> None:
    target_image.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_image, target_image)


def remap_label_file(
    source_label: Path,
    target_label: Path,
    original_names: dict[int, str],
    split_summary: dict,
) -> bool:
    target_label.parent.mkdir(parents=True, exist_ok=True)
    new_lines = []
    image_classes = set()

    if source_label.is_file():
        with source_label.open("r") as f:
            for line_number, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue

                parts = line.split()
                original_class_id = int(float(parts[0]))
                original_name = original_names.get(original_class_id)
                if original_name is None:
                    split_summary["unknown_labels"] += 1
                    print(f"Clase desconocida {original_class_id} en {source_label}:{line_number}")
                    continue

                mapped_name = map_to_15_classes(original_name)
                if mapped_name is None:
                    split_summary["dropped_labels"] += 1
                    continue

                mapped_id = NEW_CLASS_TO_ID[mapped_name]
                parts[0] = str(mapped_id)
                new_lines.append(" ".join(parts))
                split_summary["instances"][mapped_name] += 1
                image_classes.add(mapped_name)

    if not new_lines:
        split_summary["skipped_images_no_annotations"] += 1
        return False

    with target_label.open("w") as f:
        f.write("\n".join(new_lines) + "\n")

    for class_name in image_classes:
        split_summary["images"][class_name] += 1
    return True


def make_split_summary() -> dict:
    return {
        "input_images": 0,
        "output_images": 0,
        "dropped_labels": 0,
        "unknown_labels": 0,
        "skipped_images_no_annotations": 0,
        "instances": {name: 0 for name in NEW_CLASS_NAMES},
        "images": {name: 0 for name in NEW_CLASS_NAMES},
    }


def process_split(input_dir: Path, output_dir: Path, split: str, original_names: dict[int, str]) -> dict:
    source_images_dir = input_dir / split / "images"
    source_labels_dir = input_dir / split / "labels"
    target_images_dir = output_dir / split / "images"
    target_labels_dir = output_dir / split / "labels"

    if not source_images_dir.is_dir():
        raise FileNotFoundError(f"No existe carpeta de imagenes: {source_images_dir}")
    if not source_labels_dir.is_dir():
        raise FileNotFoundError(f"No existe carpeta de labels: {source_labels_dir}")

    summary = make_split_summary()
    image_paths = sorted(p for p in source_images_dir.iterdir() if p.is_file())
    summary["input_images"] = len(image_paths)

    for source_image in image_paths:
        source_label = source_labels_dir / f"{source_image.stem}.txt"
        target_label = target_labels_dir / f"{source_image.stem}.txt"
        has_annotations = remap_label_file(source_label, target_label, original_names, summary)
        if not has_annotations:
            continue

        target_image = target_images_dir / source_image.name
        copy_image(source_image, target_image)
        summary["output_images"] += 1
    return summary


def write_data_yaml(output_dir: Path) -> None:
    data_yaml = {
        "train": str(output_dir / "train" / "images"),
        "val": str(output_dir / "valid" / "images"),
        "test": str(output_dir / "test" / "images"),
        "nc": len(NEW_CLASS_NAMES),
        "names": NEW_CLASS_NAMES,
        "removed_classes": ["*forma_geometrica_indeterminada*"],
        "skip_images_without_annotations": True,
    }
    with (output_dir / "data.yaml").open("w") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False, allow_unicode=True)


def write_summary_csv(output_dir: Path, summaries: dict[str, dict]) -> None:
    csv_path = output_dir / "class_remap_summary.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "class_id", "class_name", "instances", "images_with_class"],
        )
        writer.writeheader()
        for split in SPLITS:
            summary = summaries[split]
            for class_id, class_name in enumerate(NEW_CLASS_NAMES):
                writer.writerow(
                    {
                        "split": split,
                        "class_id": class_id,
                        "class_name": class_name,
                        "instances": summary["instances"][class_name],
                        "images_with_class": summary["images"][class_name],
                    }
                )


def write_summary_yaml(output_dir: Path, summaries: dict[str, dict]) -> None:
    summary_path = output_dir / "class_remap_summary.yaml"
    serializable = {}
    for split, summary in summaries.items():
        serializable[split] = {
            "input_images": summary["input_images"],
            "output_images": summary["output_images"],
            "dropped_labels": summary["dropped_labels"],
            "unknown_labels": summary["unknown_labels"],
            "skipped_images_no_annotations": summary["skipped_images_no_annotations"],
            "instances": summary["instances"],
            "images_with_class": summary["images"],
        }
    with summary_path.open("w") as f:
        yaml.safe_dump(serializable, f, sort_keys=False, allow_unicode=True)


def print_summary(summaries: dict[str, dict]) -> None:
    for split in SPLITS:
        summary = summaries[split]
        print(f"\n[{split}]")
        print(f"Imagenes: {summary['input_images']} -> {summary['output_images']}")
        print(f"Etiquetas eliminadas: {summary['dropped_labels']}")
        print(f"Imagenes omitidas sin anotaciones: {summary['skipped_images_no_annotations']}")
        print("Instancias por clase:")
        for class_id, class_name in enumerate(NEW_CLASS_NAMES):
            instances = summary["instances"][class_name]
            images = summary["images"][class_name]
            print(f"  {class_id:02d} {class_name:24s} instancias={instances:5d} imagenes={images:4d}")


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()

    if not input_dir.exists():
        raise FileNotFoundError(f"No existe el dataset de entrada: {input_dir}")
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"Ya existe {output_dir}. Usa --overwrite para regenerar.")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = read_yaml(input_dir / "data.yaml")
    original_names = normalize_original_names(data_cfg["names"])

    summaries = {}
    for split in SPLITS:
        summaries[split] = process_split(input_dir, output_dir, split, original_names)

    write_data_yaml(output_dir)
    write_summary_csv(output_dir, summaries)
    write_summary_yaml(output_dir, summaries)
    print_summary(summaries)

    print(f"\nDataset remapeado creado en: {output_dir}")
    print(f"YAML: {output_dir / 'data.yaml'}")
    print(f"Resumen CSV: {output_dir / 'class_remap_summary.csv'}")
    print(f"Resumen YAML: {output_dir / 'class_remap_summary.yaml'}")


if __name__ == "__main__":
    main()

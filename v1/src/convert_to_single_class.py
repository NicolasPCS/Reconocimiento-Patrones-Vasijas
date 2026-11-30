from pathlib import Path
import shutil
import yaml

INPUT_DIR = Path("data/yolov11_Ceramica-Arica-1")
OUTPUT_DIR = Path("data/yolov11_singleclass")
NEW_CLASS_NAME = "pattern"

def copy_dataset(input_dir: Path, output_dir: Path):
    if output_dir.exists():
        shutil.rmtree(output_dir)

    shutil.copytree(input_dir, output_dir)
    print(f"Dataset copied at: {output_dir}")

def convert_labels_to_single_class(output_dir: Path):
    label_files = list(output_dir.rglob("labels/*.txt"))

    print(f"Tag files found: {len(label_files)}")

    for label_file in label_files:
        new_lines = []

        with open(label_file, "r") as f:
            lines = f.readlines()

        for line in lines:
            line = line.strip()

            if not line:
                continue

            parts = line.split()

            # Chanfe class to 0
            parts[0] = "0"

            new_lines.append(" ".join(parts))

        with open(label_file, "w") as f:
            f.write("\n".join(new_lines))

            if new_lines:
                f.write("\n")

    print("All the tang were converted to a single class")

def update_data_yaml(output_dir: Path):
    yaml_path = output_dir / "data.yaml"

    if not yaml_path.exists():
        raise FileNotFoundError(f"No data.yaml file found in {yaml_path}")

    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)

    data["nc"] = 1
    data["names"] = [NEW_CLASS_NAME]

    with open(yaml_path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)

    print(f"data.yaml updated with a single class: {NEW_CLASS_NAME}")

def main():
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"Input dir not found: {INPUT_DIR}")

    copy_dataset(INPUT_DIR, OUTPUT_DIR)
    convert_labels_to_single_class(OUTPUT_DIR)
    update_data_yaml(OUTPUT_DIR)

    print("\nConversion compelted.")
    print(f"New dataset: {OUTPUT_DIR}")
    print(f"YAML File: {OUTPUT_DIR / 'data.yaml'}")


if __name__ == "__main__":
    main()
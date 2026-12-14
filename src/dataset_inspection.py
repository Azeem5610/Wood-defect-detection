
from math import isfinite
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "dataset" / "raw" / "data.yaml"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def load_config(config_path: Path) -> dict:
    if not config_path.is_file():
        raise FileNotFoundError(f"Dataset configuration not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {config_path}")

    names = config.get("names")
    if isinstance(names, dict):
        class_names = [names[index] for index in sorted(names)]
    elif isinstance(names, list):
        class_names = names
    else:
        raise ValueError("data.yaml must define class names as a list or mapping")

    if config.get("nc") != len(class_names):
        raise ValueError(
            f"data.yaml declares nc={config.get('nc')} but has "
            f"{len(class_names)} class names"
        )

    return config


def validate_label_file(label_path: Path, class_count: int) -> list[str]:
    """Return human-readable errors; empty files are valid negative examples."""
    errors = []
    try:
        lines = label_path.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError:
        return ["file is not valid UTF-8 text"]

    for line_number, line in enumerate(lines, start=1):
        fields = line.split()
        if len(fields) != 5:
            errors.append(f"line {line_number}: expected 5 values, got {len(fields)}")
            continue

        try:
            class_value = float(fields[0])
            box = [float(value) for value in fields[1:]]
        except ValueError:
            errors.append(f"line {line_number}: contains a non-numeric value")
            continue

        if not isfinite(class_value) or not class_value.is_integer():
            errors.append(f"line {line_number}: class ID must be an integer")
        elif not 0 <= int(class_value) < class_count:
            errors.append(
                f"line {line_number}: class ID {int(class_value)} is outside "
                f"the valid range 0..{class_count - 1}"
            )

        if not all(isfinite(value) for value in box):
            errors.append(f"line {line_number}: box coordinates must be finite")
            continue

        x_center, y_center, width, height = box
        if not all(0 <= value <= 1 for value in (x_center, y_center, width, height)):
            errors.append(f"line {line_number}: coordinates and dimensions must be in [0, 1]")
        if width <= 0 or height <= 0:
            errors.append(f"line {line_number}: box width and height must be positive")
        if x_center - width / 2 < 0 or x_center + width / 2 > 1:
            errors.append(f"line {line_number}: box extends beyond the horizontal image bounds")
        if y_center - height / 2 < 0 or y_center + height / 2 > 1:
            errors.append(f"line {line_number}: box extends beyond the vertical image bounds")

    return errors


def main() -> int:
    config = load_config(CONFIG_PATH)
    dataset_root = CONFIG_PATH.parent
    names = config["names"]
    class_names = list(names.values()) if isinstance(names, dict) else names
    total_errors = 0

    print("========== DATASET CONFIGURATION ==========")
    print(f"Configuration file: {CONFIG_PATH}")
    print(f"Dataset root: {dataset_root}")
    print(f"Classes ({len(class_names)}): {class_names}")

    for split in SPLITS:
        split_path = config.get(split)
        if not isinstance(split_path, str):
            raise ValueError(f"data.yaml must define '{split}' as an image directory path")

        images_dir = (dataset_root / split_path).resolve()
        labels_dir = images_dir.parent / "labels"

        images = sorted(
            path for path in images_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ) if images_dir.is_dir() else []
        labels = sorted(labels_dir.glob("*.txt")) if labels_dir.is_dir() else []

        image_by_stem = {path.stem: path for path in images}
        label_by_stem = {path.stem: path for path in labels}
        missing_labels = sorted(image_by_stem.keys() - label_by_stem.keys())
        orphan_labels = sorted(label_by_stem.keys() - image_by_stem.keys())
        total_errors += len(missing_labels) + len(orphan_labels)
        invalid_label_files = 0
        invalid_rows = 0

        for stem, label_path in label_by_stem.items():
            errors = validate_label_file(label_path, len(class_names))
            if errors:
                invalid_label_files += 1
                invalid_rows += len(errors)
                total_errors += len(errors)
                print(f"  INVALID {label_path.relative_to(PROJECT_ROOT)}")
                for error in errors:
                    print(f"    - {error}")

        print(f"\n========== {split.upper()} ==========")
        print(f"Images: {len(images)}")
        print(f"Label files: {len(labels)}")
        print(f"Images without label files: {len(missing_labels)}")
        print(f"Label files without images: {len(orphan_labels)}")
        print(f"Invalid label files: {invalid_label_files} ({invalid_rows} issues)")

        for stem in missing_labels[:10]:
            print(f"  Missing label: {stem}")
        for stem in orphan_labels[:10]:
            print(f"  Label without image: {stem}")

    if total_errors:
        print(f"\nDataset inspection found {total_errors} issue(s).")
        return 1

    print("\nDataset paths, image-label pairs, label syntax, and class IDs are valid.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

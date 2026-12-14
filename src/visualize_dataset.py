"""Summarize YOLO annotations and save representative visual review sheets."""

import argparse
import json
import os
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
# Keep Matplotlib's font cache in a writable temporary location on restricted systems.
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "wood-defect-detection-matplotlib")
)
import matplotlib.pyplot as plt
import yaml
from matplotlib.patches import Rectangle


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "dataset" / "raw" / "data.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "dataset" / "processed" / "analysis"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def load_dataset_config():
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    names = config["names"]
    if isinstance(names, dict):
        class_names = [names[index] for index in sorted(names)]
    else:
        class_names = list(names)
    if config.get("nc") != len(class_names):
        raise ValueError("data.yaml 'nc' does not match its class-name list")
    return config, class_names


def read_yolo_labels(label_path: Path, class_count: int):
    """Read labels and return normalized boxes as (class_id, x, y, w, h)."""
    boxes = []
    if not label_path.is_file():
        return boxes

    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{label_path}:{line_number}: expected five YOLO values")
        class_value = float(fields[0])
        values = [float(value) for value in fields[1:]]
        if not class_value.is_integer() or not 0 <= int(class_value) < class_count:
            raise ValueError(f"{label_path}:{line_number}: invalid class ID {fields[0]}")
        if not all(0 <= value <= 1 for value in values):
            raise ValueError(f"{label_path}:{line_number}: box values must be in [0, 1]")
        boxes.append((int(class_value), *values))
    return boxes


def scan_dataset(config, class_names):
    results = {}
    for split in SPLITS:
        split_path = config.get(split)
        if not isinstance(split_path, str):
            raise ValueError(f"data.yaml must define '{split}' as an image directory path")
        images_dir = (CONFIG_PATH.parent / split_path).resolve()
        if not images_dir.is_dir():
            raise FileNotFoundError(f"Image directory does not exist: {images_dir}")

        split_data = {
            "images": [],
            "instance_counts": Counter(),
            "image_counts": Counter(),
            "empty_images": 0,
            "bbox_widths": [],
            "bbox_heights": [],
            "bbox_areas": [],
            "missing_labels": [],
        }
        for image_path in sorted(images_dir.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            label_path = images_dir.parent / "labels" / f"{image_path.stem}.txt"
            if not label_path.is_file():
                split_data["missing_labels"].append(image_path.name)
            boxes = read_yolo_labels(label_path, len(class_names))
            present_classes = set()
            for class_id, _, _, width, height in boxes:
                split_data["instance_counts"][class_id] += 1
                present_classes.add(class_id)
                split_data["bbox_widths"].append(width)
                split_data["bbox_heights"].append(height)
                split_data["bbox_areas"].append(width * height)
            for class_id in present_classes:
                split_data["image_counts"][class_id] += 1
            if not boxes:
                split_data["empty_images"] += 1
            split_data["images"].append({
                "path": image_path,
                "label_path": label_path,
                "boxes": boxes,
            })
        results[split] = split_data
    return results


def select_samples(images, class_count, samples_per_class, sample_limit, seed):
    rng = random.Random(seed)
    candidates_by_class = defaultdict(list)
    for item in images:
        for class_id in {box[0] for box in item["boxes"]}:
            candidates_by_class[class_id].append(item)

    selected = []
    selected_paths = set()
    for class_id in range(class_count):
        candidates = candidates_by_class[class_id][:]
        rng.shuffle(candidates)
        added = 0
        for item in candidates:
            key = item["path"]
            if key in selected_paths:
                continue
            selected.append(item)
            selected_paths.add(key)
            added += 1
            if added >= samples_per_class or len(selected) >= sample_limit:
                break
        if len(selected) >= sample_limit:
            break

    remaining = [item for item in images if item["path"] not in selected_paths]
    rng.shuffle(remaining)
    selected.extend(remaining[: max(0, sample_limit - len(selected))])
    return selected


def draw_contact_sheet(split, items, class_names, output_path):
    if not items:
        print(f"No images found for {split}; skipped its contact sheet.")
        return

    columns = 3
    rows = (len(items) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(15, 4.2 * rows), squeeze=False)
    palette = plt.get_cmap("tab10")

    for ax, item in zip(axes.flat, items):
        image_bgr = cv2.imread(str(item["path"]))
        if image_bgr is None:
            ax.set_title(f"Unreadable: {item['path'].name}")
            ax.axis("off")
            continue
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        height, width = image_rgb.shape[:2]
        ax.imshow(image_rgb)
        ax.set_title(item["path"].name, fontsize=9)
        for class_id, x_center, y_center, box_width, box_height in item["boxes"]:
            x = (x_center - box_width / 2) * width
            y = (y_center - box_height / 2) * height
            rect = Rectangle(
                (x, y), box_width * width, box_height * height,
                fill=False, edgecolor=palette(class_id), linewidth=2,
            )
            ax.add_patch(rect)
            ax.text(
                x, max(0, y - 3), class_names[class_id], color="white", fontsize=8,
                bbox={"facecolor": palette(class_id), "alpha": 0.85, "pad": 2},
            )
        ax.axis("off")

    for ax in axes.flat[len(items):]:
        ax.axis("off")
    fig.suptitle(f"{split.upper()} annotation samples", fontsize=16)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def summarize(split_data, class_names):
    summary = {}
    for split, data in split_data.items():
        summary[split] = {
            "image_count": len(data["images"]),
            "label_file_count": len(data["images"]) - len(data["missing_labels"]),
            "missing_label_images": data["missing_labels"],
            "empty_annotation_images": data["empty_images"],
            "instances_by_class": {
                name: data["instance_counts"][class_id]
                for class_id, name in enumerate(class_names)
            },
            "images_by_class": {
                name: data["image_counts"][class_id]
                for class_id, name in enumerate(class_names)
            },
            "bbox_normalized_stats": {},
        }
        for metric, key in (
            ("width", "bbox_widths"),
            ("height", "bbox_heights"),
            ("area_fraction", "bbox_areas"),
        ):
            values = sorted(data[key])
            summary[split]["bbox_normalized_stats"][metric] = (
                {
                    "min": values[0],
                    "median": values[len(values) // 2],
                    "max": values[-1],
                }
                if values else None
            )
    return summary


def save_distribution_chart(split_data, class_names, output_path):
    splits = list(split_data)
    class_ids = list(range(len(class_names)))
    bar_width = 0.8 / len(splits)
    fig, ax = plt.subplots(figsize=(12, 6))
    for split_index, split in enumerate(splits):
        counts = [split_data[split]["instance_counts"][class_id] for class_id in class_ids]
        offsets = [class_id + (split_index - (len(splits) - 1) / 2) * bar_width for class_id in class_ids]
        ax.bar(offsets, counts, width=bar_width, label=split.upper())
    ax.set_xticks(class_ids, class_names, rotation=20, ha="right")
    ax.set_ylabel("Annotated defect instances")
    ax.set_title("Defect class distribution by split")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--samples-per-class", type=int, default=2)
    parser.add_argument("--sample-limit", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.samples_per_class < 1 or args.sample_limit < 1:
        parser.error("sample counts must be positive")

    config, class_names = load_dataset_config()
    split_data = scan_dataset(config, class_names)
    output_dir = args.output_dir if args.output_dir.is_absolute() else PROJECT_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = summarize(split_data, class_names)
    (output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    save_distribution_chart(split_data, class_names, output_dir / "class_distribution.png")

    with (output_dir / "class_distribution.csv").open("w", encoding="utf-8", newline="") as file:
        file.write("split,class,instances,images\n")
        for split, data in split_data.items():
            for class_id, class_name in enumerate(class_names):
                file.write(
                    f"{split},{class_name},{data['instance_counts'][class_id]},"
                    f"{data['image_counts'][class_id]}\n"
                )

    print("Dataset distribution (instances / images containing class):")
    for split, data in split_data.items():
        print(f"\n{split.upper()} - {len(data['images'])} images")
        for class_id, class_name in enumerate(class_names):
            print(
                f"  {class_name}: {data['instance_counts'][class_id]} instances / "
                f"{data['image_counts'][class_id]} images"
            )
        print(f"  Empty annotations: {data['empty_images']}")
        print(f"  Images missing label files: {len(data['missing_labels'])}")

    for split, data in split_data.items():
        samples = select_samples(
            data["images"], len(class_names), args.samples_per_class,
            args.sample_limit, args.seed,
        )
        sheet_path = output_dir / f"{split}_annotation_samples.png"
        draw_contact_sheet(split, samples, class_names, sheet_path)
        print(f"Saved {split} sample sheet: {sheet_path}")

    chart_path = output_dir / "class_distribution.png"
    print(f"Saved class distribution chart: {chart_path}")
    print(f"Saved summary: {output_dir / 'dataset_summary.json'}")


if __name__ == "__main__":
    main()

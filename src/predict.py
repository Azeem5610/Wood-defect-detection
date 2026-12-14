"""Run a trained wood-defect detector on an image or directory of images."""

import argparse
from collections import Counter
from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = (
    PROJECT_ROOT / "runs" / "wood_yolo26n_baseline" / "weights" / "best.pt"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "runs" / "local_predictions"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", required=True, type=Path,
        help="Path to one image or a directory of images",
    )
    parser.add_argument(
        "--model", type=Path, default=DEFAULT_MODEL,
        help=f"Trained YOLO weights (default: {DEFAULT_MODEL})",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT,
        help=f"Directory for annotated predictions (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--device", default="cpu",
        help="Inference device; defaults to cpu for this project laptop",
    )
    args = parser.parse_args()

    if not args.model.is_file():
        parser.error(f"Model weights not found: {args.model}")
    if not args.source.exists():
        parser.error(f"Prediction source not found: {args.source}")
    if not args.source.is_file() and not args.source.is_dir():
        parser.error(f"Source must be an image file or directory: {args.source}")
    if not 0 < args.conf < 1:
        parser.error("--conf must be greater than 0 and less than 1")
    if args.imgsz < 32:
        parser.error("--imgsz must be at least 32")

    return args


def main():
    args = parse_args()
    model = YOLO(str(args.model))
    output_dir = args.output.resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    results = model.predict(
        source=str(args.source.resolve()),
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        save=True,
        project=str(output_dir.parent),
        name=output_dir.name,
        exist_ok=True,
    )

    for result in results:
        counts = Counter(
            model.names[int(class_id)]
            for class_id in result.boxes.cls.tolist()
        ) if result.boxes is not None else Counter()
        detections = ", ".join(
            f"{class_name}: {count}" for class_name, count in sorted(counts.items())
        ) or "no defects detected"
        print(f"{Path(result.path).name}: {detections}")

    print(f"Annotated predictions saved to: {output_dir}")


if __name__ == "__main__":
    main()

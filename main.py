import argparse
from pathlib import Path

from pipeline import run_batch


PROJECT_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run YOLO pothole segmentation and optional MiDaS depth estimation."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_DIR / "input",
        help="An image file or a directory of images (default: input/).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_DIR / "best.pt",
        help="YOLO segmentation checkpoint (default: best.pt).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_DIR / "output" / "yolo11-batch",
        help="Directory for generated results.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Minimum detection confidence, from 0 to 1 (default: 0.25).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="YOLO inference image size (default: 640).",
    )
    parser.add_argument(
        "--no-depth",
        action="store_true",
        help="Run YOLO only; skip MiDaS depth estimation.",
    )
    args = parser.parse_args()

    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1.")
    if args.imgsz <= 0:
        parser.error("--imgsz must be greater than zero.")

    run_batch(
        input_path=args.input,
        model_path=args.model,
        output_dir=args.output,
        confidence=args.conf,
        image_size=args.imgsz,
        run_depth=not args.no_depth,
    )


if __name__ == "__main__":
    main()

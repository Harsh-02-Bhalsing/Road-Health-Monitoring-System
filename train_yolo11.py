import argparse
import hashlib
import json
import math
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import yaml
from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
SPLITS = ("train", "valid", "test")


def _read_dataset(dataset_dir: Path) -> dict[str, Any]:
    config_path = dataset_dir / "data.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Dataset config not found: {config_path}")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Invalid dataset config: {config_path}")
    if config.get("names") != ["pothole"] or config.get("nc") != 1:
        raise ValueError(
            f"{config_path} must define exactly one class named 'pothole'."
        )

    splits: dict[str, list[dict[str, Any]]] = {}
    for split in SPLITS:
        image_dir = dataset_dir / split / "images"
        label_dir = dataset_dir / split / "labels"
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(
                f"Expected both {image_dir} and {label_dir}."
            )

        images = sorted(
            path
            for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        labels = {path.stem: path for path in label_dir.glob("*.txt")}
        image_stems = {path.stem for path in images}
        missing_labels = image_stems - labels.keys()
        orphan_labels = labels.keys() - image_stems
        if missing_labels or orphan_labels:
            raise ValueError(
                f"Image/label mismatch in {dataset_dir.name}/{split}: "
                f"{len(missing_labels)} missing labels, "
                f"{len(orphan_labels)} orphan labels."
            )

        samples: list[dict[str, Any]] = []
        for image_path in images:
            label_path = labels[image_path.stem]
            lines = [
                line.strip()
                for line in label_path.read_text(encoding="utf-8-sig").splitlines()
                if line.strip()
            ]
            box_only = False
            polygon_count = 0
            for line_number, line in enumerate(lines, start=1):
                parts = line.split()
                if len(parts) == 5:
                    box_only = True
                    continue
                if len(parts) < 7 or (len(parts) - 1) % 2:
                    raise ValueError(
                        f"Malformed segmentation label at "
                        f"{label_path}:{line_number}."
                    )
                try:
                    class_id = int(parts[0])
                    coordinates = [float(value) for value in parts[1:]]
                except ValueError as error:
                    raise ValueError(
                        f"Non-numeric segmentation label at "
                        f"{label_path}:{line_number}."
                    ) from error
                if class_id != 0:
                    raise ValueError(
                        f"Unexpected class ID {class_id} at "
                        f"{label_path}:{line_number}; expected 0."
                    )
                if not all(
                    math.isfinite(value) and 0 <= value <= 1
                    for value in coordinates
                ):
                    raise ValueError(
                        f"Invalid normalized coordinates at "
                        f"{label_path}:{line_number}."
                    )
                polygon_count += 1

            samples.append(
                {
                    "image": image_path,
                    "label": label_path,
                    "split": split,
                    "dataset": dataset_dir.name,
                    "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
                    "box_only": box_only,
                    "polygons": polygon_count,
                    "empty_label": not lines,
                }
            )
        splits[split] = samples

    return {"name": dataset_dir.name, "splits": splits}


def _link_or_copy(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def prepare_dataset(datasets_dir: Path, output_dir: Path) -> tuple[Path, dict[str, Any]]:
    source_dirs = sorted(
        path
        for path in datasets_dir.iterdir()
        if path.is_dir() and (path / "data.yaml").is_file()
    )
    if not source_dirs:
        raise FileNotFoundError(f"No dataset folders containing data.yaml in {datasets_dir}")

    datasets = [_read_dataset(path) for path in source_dirs]
    samples_by_split: dict[str, list[dict[str, Any]]] = {
        split: [
            sample
            for dataset in datasets
            for sample in dataset["splits"][split]
        ]
        for split in SPLITS
    }

    excluded_box_samples = Counter()
    eligible: dict[str, list[dict[str, Any]]] = {}
    for split, samples in samples_by_split.items():
        eligible[split] = []
        for sample in samples:
            if sample["box_only"]:
                excluded_box_samples[split] += 1
            else:
                eligible[split].append(sample)

    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Prepared dataset directory is not empty: {output_dir}. "
            "Choose a new --data-dir rather than overwriting existing files."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    selected: dict[str, list[dict[str, Any]]] = {
        split: [] for split in SPLITS
    }
    seen_hashes: set[str] = set()
    duplicate_exclusions = Counter()
    for split in ("test", "valid", "train"):
        for sample in eligible[split]:
            digest = sample["sha256"]
            if digest in seen_hashes:
                duplicate_exclusions[split] += 1
                continue
            seen_hashes.add(digest)
            selected[split].append(sample)

    for split in SPLITS:
        image_output = output_dir / split / "images"
        label_output = output_dir / split / "labels"
        image_output.mkdir(parents=True, exist_ok=True)
        label_output.mkdir(parents=True, exist_ok=True)
        for sample in selected[split]:
            filename = (
                f"{sample['dataset']}__{sample['image'].name}"
            )
            _link_or_copy(sample["image"], image_output / filename)
            _link_or_copy(
                sample["label"],
                label_output / f"{Path(filename).stem}.txt",
            )

    data_config = {
        "path": output_dir.as_posix(),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 1,
        "names": ["pothole"],
    }
    data_yaml = output_dir / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(data_config, sort_keys=False),
        encoding="utf-8",
    )

    report: dict[str, Any] = {
        "source_datasets": [dataset["name"] for dataset in datasets],
        "output_dataset": str(output_dir),
        "dataset_yaml": str(data_yaml),
        "excluded_images_with_box_labels": dict(excluded_box_samples),
        "excluded_exact_duplicates": dict(duplicate_exclusions),
        "splits": {},
    }
    for split in SPLITS:
        report["splits"][split] = {
            "images": len(selected[split]),
            "pothole_polygons": sum(
                sample["polygons"] for sample in selected[split]
            ),
            "empty_label_images": sum(
                sample["empty_label"] for sample in selected[split]
            ),
        }

    report_path = output_dir / "preparation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return data_yaml, report


def _metric_values(metrics: Any) -> dict[str, float]:
    values: dict[str, float] = {}
    for prefix, metric in (("box", metrics.box), ("mask", metrics.seg)):
        values[f"{prefix}_precision"] = float(metric.mp)
        values[f"{prefix}_recall"] = float(metric.mr)
        values[f"{prefix}_map50"] = float(metric.map50)
        values[f"{prefix}_map50_95"] = float(metric.map)
    return values


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Clean, merge and fine-tune YOLO11-seg on the project's "
            "pothole datasets."
        )
    )
    parser.add_argument(
        "--datasets",
        type=Path,
        default=PROJECT_DIR / "Datasets",
        help="Folder containing dataset directories with data.yaml files.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_DIR / "output" / "training" / "clean_dataset",
        help="Destination for the cleaned, deduplicated dataset.",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=PROJECT_DIR / "best.pt",
        help="Starting YOLO11 segmentation checkpoint.",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=PROJECT_DIR / "output" / "training" / "runs",
        help="Training run output directory.",
    )
    parser.add_argument("--name", default="yolo11m-pothole")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--device",
        default=None,
        help="CUDA device such as 0, or cpu. Defaults to CUDA if available.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Prepare and audit the dataset without training.",
    )
    args = parser.parse_args()

    if args.epochs < 1 or args.imgsz < 1 or args.batch < 1:
        parser.error("--epochs, --imgsz, and --batch must be positive.")
    if args.patience < 0 or args.workers < 0:
        parser.error("--patience and --workers cannot be negative.")

    dataset_yaml, report = prepare_dataset(args.datasets, args.data_dir)
    print(f"Prepared dataset: {dataset_yaml}")
    for split, counts in report["splits"].items():
        print(
            f"{split}: {counts['images']} images, "
            f"{counts['pothole_polygons']} pothole polygons, "
            f"{counts['empty_label_images']} empty-label images"
        )
    print(
        "Excluded images with mixed box-only labels:",
        report["excluded_images_with_box_labels"],
    )
    print("Excluded duplicate images:", report["excluded_exact_duplicates"])
    if args.prepare_only:
        return

    weights = args.weights.expanduser().resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Starting checkpoint not found: {weights}")
    device = args.device or ("0" if torch.cuda.is_available() else "cpu")
    model = YOLO(str(weights))
    if model.task != "segment":
        raise ValueError(
            f"Expected a YOLO segmentation model, got {model.task!r}."
        )
    run_project = str(args.project.expanduser().resolve())
    baseline_metrics = model.val(
        data=str(dataset_yaml),
        split="val",
        imgsz=args.imgsz,
        batch=args.batch,
        workers=0,
        device=device,
        plots=True,
        project=run_project,
        name=f"{args.name}-baseline-val",
    )
    baseline_values = _metric_values(baseline_metrics)
    print(f"Baseline validation metrics: {baseline_values}")

    train_results = model.train(
        data=str(dataset_yaml),
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=device,
        project=run_project,
        name=args.name,
        cache=False,
        close_mosaic=10,
        seed=42,
        deterministic=True,
        plots=True,
    )
    del train_results

    best_weights = Path(model.trainer.best).resolve()
    if not best_weights.is_file():
        raise FileNotFoundError(
            f"Training completed but best checkpoint was not found: {best_weights}"
        )
    print(f"Best checkpoint: {best_weights}")

    best_model = YOLO(str(best_weights))
    tuned_validation = best_model.val(
        data=str(dataset_yaml),
        split="val",
        imgsz=args.imgsz,
        batch=args.batch,
        workers=0,
        device=device,
        plots=True,
        project=run_project,
        name=f"{args.name}-tuned-val",
    )
    test_metrics = best_model.val(
        data=str(dataset_yaml),
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        workers=0,
        device=device,
        plots=True,
        project=run_project,
        name=f"{args.name}-test",
    )
    summary = {
        "starting_weights": str(weights),
        "best_weights": str(best_weights),
        "dataset_yaml": str(dataset_yaml),
        "device": str(device),
        "training": {
            "epochs_requested": args.epochs,
            "patience": args.patience,
            "image_size": args.imgsz,
            "batch_size": args.batch,
        },
        "baseline_validation_metrics": baseline_values,
        "fine_tuned_validation_metrics": _metric_values(tuned_validation),
        "held_out_test_metrics": _metric_values(test_metrics),
        "note": (
            "Metrics are measured on the held-out test split. "
            "Choose a deployment confidence threshold using validation data."
        ),
    }
    summary_path = Path(model.trainer.save_dir) / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Held-out test metrics: {summary['held_out_test_metrics']}")
    print(f"Training summary: {summary_path}")


if __name__ == "__main__":
    main()

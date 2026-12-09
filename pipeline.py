import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as functional
import ultralytics
from ultralytics import YOLO


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}


def _image_files(input_path: Path) -> tuple[list[Path], Path]:
    path = input_path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Input path does not exist: {path}")
    if path.is_file():
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported image format: {path}")
        return [path], path.parent
    if not path.is_dir():
        raise ValueError(f"Input path is not a file or directory: {path}")

    files = sorted(
        candidate
        for candidate in path.rglob("*")
        if candidate.is_file() and candidate.suffix.lower() in IMAGE_SUFFIXES
    )
    if not files:
        raise FileNotFoundError(f"No supported images found in: {path}")
    return files, path


def _write_image(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write image: {path}")


def _normalize(values: np.ndarray) -> np.ndarray:
    finite = np.isfinite(values)
    if not finite.any():
        raise ValueError("Depth model returned no finite values.")
    minimum = float(values[finite].min())
    maximum = float(values[finite].max())
    normalized = np.zeros(values.shape, dtype=np.float32)
    if maximum > minimum:
        normalized[finite] = (values[finite] - minimum) / (maximum - minimum)
    return normalized


def _output_image_dir(image_path: Path, input_root: Path, output_root: Path) -> Path:
    relative = image_path.relative_to(input_root)
    folder_name = relative.as_posix().replace("/", "__")
    return output_root / folder_name


def _load_depth_model(device: str) -> tuple[torch.nn.Module, Any]:
    model = torch.hub.load("intel-isl/MiDaS", "DPT_Hybrid")
    model.to(device)
    model.eval()
    transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
    return model, transforms.dpt_transform


def _estimate_depth(
    model: torch.nn.Module,
    transform: Any,
    image_rgb: np.ndarray,
    image_shape: tuple[int, int],
    device: str,
) -> np.ndarray:
    input_batch = transform(image_rgb).to(device)
    with torch.inference_mode():
        prediction = model(input_batch)
        prediction = functional.interpolate(
            prediction.unsqueeze(1),
            size=image_shape,
            mode="bicubic",
            align_corners=False,
        )[0, 0]
    return prediction.cpu().numpy().astype(np.float32, copy=False)


def _process_image(
    image_path: Path,
    input_root: Path,
    output_root: Path,
    image: np.ndarray,
    yolo_model: YOLO,
    device: str,
    confidence: float,
    image_size: int,
    depth_model: torch.nn.Module | None,
    depth_transform: Any,
) -> dict[str, Any]:
    image_dir = _output_image_dir(image_path, input_root, output_root)
    image_dir.mkdir(parents=True, exist_ok=True)
    height, width = image.shape[:2]

    result = yolo_model.predict(
        source=image,
        device=device,
        conf=confidence,
        imgsz=image_size,
        verbose=False,
    )[0]
    if result.orig_shape != (height, width):
        raise RuntimeError(
            f"YOLO returned an unexpected image shape for {image_path}: "
            f"{result.orig_shape}"
        )

    boxes = result.boxes
    detections: list[dict[str, Any]] = []
    detection_count = len(boxes) if boxes is not None else 0
    combined_mask = np.zeros((height, width), dtype=np.uint8)

    if result.masks is not None:
        mask_data = result.masks.data.detach().cpu().numpy()
        if len(mask_data) != detection_count:
            raise RuntimeError(
                f"YOLO returned {len(mask_data)} masks for {detection_count} "
                f"detections in {image_path}"
            )
        for index, mask in enumerate(mask_data):
            if mask.shape != (height, width):
                mask = cv2.resize(
                    mask,
                    (width, height),
                    interpolation=cv2.INTER_NEAREST,
                )
            binary_mask = mask > 0.5
            combined_mask[binary_mask] = 255

            box = boxes[index]
            class_id = int(box.cls.item())
            class_names = yolo_model.names
            detections.append(
                {
                    "class_id": class_id,
                    "class_name": class_names[class_id],
                    "confidence": round(float(box.conf.item()), 6),
                    "xyxy": [round(float(value), 2) for value in box.xyxy[0]],
                    "mask_pixels": int(binary_mask.sum()),
                }
            )
    elif detection_count:
        raise RuntimeError(
            f"YOLO detected objects but returned no segmentation masks for {image_path}"
        )

    mask_pixels = int(np.count_nonzero(combined_mask))
    _write_image(image_dir / "pothole_mask.png", combined_mask)
    _write_image(image_dir / "yolo_result.jpg", result.plot())

    record: dict[str, Any] = {
        "image": str(image_path),
        "status": "ok",
        "output_directory": str(image_dir),
        "image_size": [width, height],
        "detection_count": detection_count,
        "mask_pixels": mask_pixels,
        "detections": detections,
        "outputs": {
            "mask": "pothole_mask.png",
            "annotated_image": "yolo_result.jpg",
        },
    }

    if depth_model is not None:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        depth = _estimate_depth(
            depth_model,
            depth_transform,
            image_rgb,
            (height, width),
            device,
        )
        normalized_depth = _normalize(depth)
        depth_image = np.clip(normalized_depth * 255, 0, 255).astype(np.uint8)
        _write_image(image_dir / "depth_map.png", depth_image)

        depth_outputs = ["depth_map.png"]
        if mask_pixels:
            mask_bool = combined_mask > 0
            pothole_values = depth[mask_bool]
            pothole_normalized = _normalize(pothole_values)
            pothole_depth = np.zeros((height, width), dtype=np.uint8)
            pothole_depth[mask_bool] = np.clip(
                pothole_normalized * 255, 0, 255
            ).astype(np.uint8)
            depth_color = cv2.applyColorMap(depth_image, cv2.COLORMAP_INFERNO)
            depth_overlay = np.zeros_like(depth_color)
            depth_overlay[mask_bool] = depth_color[mask_bool]

            _write_image(image_dir / "pothole_depth.png", pothole_depth)
            _write_image(image_dir / "pothole_depth_overlay.png", depth_overlay)
            depth_outputs.extend(
                ["pothole_depth.png", "pothole_depth_overlay.png"]
            )
            record["relative_depth"] = {
                "units": "MiDaS relative prediction; not metric depth",
                "minimum": round(float(np.min(pothole_values)), 6),
                "median": round(float(np.median(pothole_values)), 6),
                "maximum": round(float(np.max(pothole_values)), 6),
            }
        record["outputs"]["depth"] = depth_outputs

    result_path = image_dir / "results.json"
    result_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def run_batch(
    input_path: Path,
    model_path: Path,
    output_dir: Path,
    confidence: float = 0.25,
    image_size: int = 640,
    run_depth: bool = True,
) -> dict[str, Any]:
    input_files, input_root = _image_files(input_path)
    checkpoint = model_path.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"YOLO model checkpoint not found: {checkpoint}")

    output_root = output_dir.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"YOLO version: {ultralytics.__version__}")

    yolo_model = YOLO(str(checkpoint))
    if yolo_model.task != "segment":
        raise ValueError(
            f"Expected a YOLO segmentation model, got task {yolo_model.task!r}."
        )
    print(f"Loaded {yolo_model.task} model: {checkpoint.name}")

    readable_images: list[tuple[Path, np.ndarray]] = []
    records: list[dict[str, Any]] = []
    for image_path in input_files:
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Skipping unreadable image: {image_path}")
            records.append(
                {
                    "image": str(image_path),
                    "status": "skipped",
                    "reason": "OpenCV could not decode this image.",
                    "detection_count": 0,
                    "mask_pixels": 0,
                }
            )
        else:
            readable_images.append((image_path, image))

    depth_model = None
    depth_transform = None
    if run_depth and readable_images:
        print("Loading MiDaS depth model...")
        depth_model, depth_transform = _load_depth_model(device)

    for index, (image_path, image) in enumerate(readable_images, start=1):
        print(f"Processing {index}/{len(readable_images)}: {image_path.name}")
        record = _process_image(
            image_path=image_path,
            input_root=input_root,
            output_root=output_root,
            image=image,
            yolo_model=yolo_model,
            device=device,
            confidence=confidence,
            image_size=image_size,
            depth_model=depth_model,
            depth_transform=depth_transform,
        )
        records.append(record)
        if record["detections"]:
            for detection_index, detection in enumerate(record["detections"], start=1):
                print(
                    f"  {detection['class_name']} #{detection_index}: "
                    f"confidence={detection['confidence']:.3f}, "
                    f"mask_pixels={detection['mask_pixels']}, "
                    f"box={detection['xyxy']}"
                )
        else:
            print(f"  No potholes detected at confidence >= {confidence:.2f}.")
        if "relative_depth" in record:
            depth_stats = record["relative_depth"]
            print(
                "  MiDaS relative depth "
                f"(min/median/max)={depth_stats['minimum']}/"
                f"{depth_stats['median']}/{depth_stats['maximum']} "
                "(not metric)"
            )
        image_output_dir = Path(record["output_directory"])
        print(f"  Annotated image: {image_output_dir / 'yolo_result.jpg'}")
        print(f"  Pothole mask:    {image_output_dir / 'pothole_mask.png'}")
        if "depth" in record["outputs"]:
            print(f"  Depth outputs:   {image_output_dir}")
        print(f"  Image report:    {image_output_dir / 'results.json'}")

    summary = {
        "model": str(checkpoint),
        "model_task": yolo_model.task,
        "ultralytics_version": ultralytics.__version__,
        "device": device,
        "confidence_threshold": confidence,
        "image_size": image_size,
        "depth_enabled": run_depth,
        "images_found": len(input_files),
        "images_processed": len(readable_images),
        "images_skipped": len(input_files) - len(readable_images),
        "detections_total": sum(item["detection_count"] for item in records),
        "results": records,
    }
    summary_path = output_root / "batch_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Batch summary: {summary_path}")
    print(
        f"Completed: {summary['images_processed']} processed, "
        f"{summary['images_skipped']} skipped, "
        f"{summary['detections_total']} detections."
    )
    return summary

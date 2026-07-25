import argparse
import os
from pathlib import Path
import cv2
from ultralytics import YOLO


MODEL_PATH = "models/yolo26n.pt"
DEFAULT_CLASSES = [39]
DEFAULT_CONFIDENCE = 0.20
DEFAULT_ANNOTATED_DIR = "data/annotated"
DEFAULT_PROCESSED_DIR = "data/processed"


def maybe_bootstrap_registry() -> None:
    """Optionally populate the local COLA registry once at script startup."""
    if os.getenv("OCR_BOOTSTRAP_COLA_DB", "0") != "1":
        return

    from src.database.db_manager import populate_database

    stats = populate_database()
    print("Registry bootstrap:", stats)


def load_model(model_path: str = MODEL_PATH) -> YOLO:
    """Load and return the YOLO model used for bottle detection."""
    return YOLO(model_path)


def detect_bottles(
    image_path: str,
    model=None,
    classes=None,
    conf: float = DEFAULT_CONFIDENCE,
    line_thickness: int = 10,
) -> tuple[cv2.Mat, object, list[cv2.Mat]]:
    """Run bottle detection on a single image and return the annotated image, boxes, and cropped detections."""
    if classes is None:
        classes = DEFAULT_CLASSES

    if model is None:
        model = load_model()

    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = model.predict(source=image_rgb, classes=classes, conf=conf)
    boxes = results[0].boxes.xyxy.cpu().numpy()

    annotated_image = image.copy()
    cropped_images: list[cv2.Mat] = []
    for box in boxes:
        x1, y1, x2, y2 = map(int, box)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), max(0, x2), max(0, y2)
        crop = image[y1:y2, x1:x2]
        cropped_images.append(crop)
        cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), line_thickness)

    return annotated_image, boxes, cropped_images


def save_detections(
    image_path: str,
    annotated_image: cv2.Mat,
    cropped_images,
    annotated_dir: str = DEFAULT_ANNOTATED_DIR,
    processed_dir: str = DEFAULT_PROCESSED_DIR,
) -> tuple[Path, list[Path]]:
    """Save the annotated image to the annotated folder and cropped images to the processed folder."""
    annotated_dir_path = Path(annotated_dir)
    annotated_dir_path.mkdir(parents=True, exist_ok=True)

    processed_dir_path = Path(processed_dir)
    processed_dir_path.mkdir(parents=True, exist_ok=True)

    annotated_path = annotated_dir_path / f"annotated_{Path(image_path).stem}.jpeg"
    success = cv2.imwrite(str(annotated_path), annotated_image)
    if not success:
        raise OSError(f"Failed to save annotated image to {annotated_path}")

    crop_paths: list[Path] = []
    for crop in cropped_images:
        crop_path = processed_dir_path / f"cropped_{Path(image_path).name}"
        success = cv2.imwrite(str(crop_path), crop)
        if not success:
            raise OSError(f"Failed to save cropped image to {crop_path}")
        crop_paths.append(crop_path)

    return annotated_path, crop_paths


def run_inference(
    image_path: str,
    model_path: str = MODEL_PATH,
    conf: float = DEFAULT_CONFIDENCE,
    annotated_dir: str = DEFAULT_ANNOTATED_DIR,
    processed_dir: str = DEFAULT_PROCESSED_DIR,
) -> tuple[Path, list[Path], int, list]:
    """Run inference for a single image, save annotated and cropped outputs, and return details."""
    model = load_model(model_path)
    annotated_image, boxes, cropped_images = detect_bottles(image_path, model, conf=conf)
    annotated_path, crop_paths = save_detections(
        image_path,
        annotated_image,
        cropped_images,
        annotated_dir=annotated_dir,
        processed_dir=processed_dir,
    )

    return annotated_path, crop_paths, len(boxes), cropped_images


def build_argument_parser() -> argparse.ArgumentParser:
    """Create a clean command-line interface for the detection script."""
    parser = argparse.ArgumentParser(description="Detect bottles in a single image")
    parser.add_argument("image_path", help="Path to the input image")
    parser.add_argument("--model-path", default=MODEL_PATH, help="Path to the YOLO model")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONFIDENCE, help="Confidence threshold")
    parser.add_argument("--annotated-dir", default=DEFAULT_ANNOTATED_DIR, help="Directory to save annotated images")
    parser.add_argument("--processed-dir", default=DEFAULT_PROCESSED_DIR, help="Directory to save cropped images")
    return parser


def main() -> None:
    """Entry point for the CLI."""
    maybe_bootstrap_registry()

    parser = build_argument_parser()
    args = parser.parse_args()

    annotated_path, crop_paths, count, cropped_images = run_inference(
        image_path=args.image_path,
        model_path=args.model_path,
        conf=args.conf,
        annotated_dir=args.annotated_dir,
        processed_dir=args.processed_dir,
    )

    print(f"Detected {count} bottle(s) in {args.image_path}")
    print(f"Saved annotated image to {annotated_path}")
    print("Saved cropped images:")
    for path in crop_paths:
        print(f"- {path}")

    if cropped_images:
        print(f"Returned {len(cropped_images)} cropped image(s)")


if __name__ == "__main__":
    main()


from pathlib import Path
import cv2
import yaml
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

# ==========================================================
# CONFIGURATION
# ==========================================================

DATASET_PATH = Path(r"content\pcb-2")

IMAGE_DIR = DATASET_PATH / "test" / "images"
LABEL_DIR = DATASET_PATH / "test" / "labels"
DATA_YAML = DATASET_PATH / "data.yaml"

# Both INT8 ONNX models
MODEL_1_PATH = Path(r"PTQ\best (1)_int8.onnx")
MODEL_2_PATH = Path(r"QAT\best_qat_fiq_packed.onnx")

OUTPUT_DIR = Path("evaluation_results")
GT_DIR = OUTPUT_DIR / "ground_truth"
MODEL_1_DIR = OUTPUT_DIR / "int8_model_1_sahi"
MODEL_2_DIR = OUTPUT_DIR / "int8_model_2_sahi"

# SAHI settings used in your earlier project
SLICE_SIZE = 512
OVERLAP = 0.20

CONF_THRESHOLD = 0.35
MATCH_THRESHOLD = 0.50

for folder in (GT_DIR, MODEL_1_DIR, MODEL_2_DIR):
    folder.mkdir(parents=True, exist_ok=True)

# ==========================================================
# LOAD DATASET CLASS NAMES
# ==========================================================

with open(DATA_YAML, "r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

names = data["names"]

if isinstance(names, list):
    CLASS_NAMES = names
else:
    CLASS_NAMES = [
        names[k] for k in sorted(names, key=lambda x: int(x))
    ]

print("Classes:", CLASS_NAMES)

# ==========================================================
# LOAD BOTH INT8 MODELS
# ==========================================================

def load_model(model_path):
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path.resolve()}"
        )

    print(f"Loading {model_path}...")

    return AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=str(model_path),
        confidence_threshold=CONF_THRESHOLD,
        device="cpu",
    )


model1 = load_model(MODEL_1_PATH)
model2 = load_model(MODEL_2_PATH)

# ==========================================================
# GROUND-TRUTH VISUALIZATION
# YOLO FORMAT: class_id xc yc width height
# Coordinates are normalized between 0 and 1.
# ==========================================================

def save_ground_truth(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        print("Cannot read:", image_path)
        return

    h, w = image.shape[:2]
    label_path = LABEL_DIR / f"{image_path.stem}.txt"

    if not label_path.exists():
        print("Missing label:", label_path)
        return

    for line in label_path.read_text().splitlines():
        values = line.split()

        if len(values) < 5:
            continue

        class_id = int(float(values[0]))
        xc, yc, bw, bh = map(float, values[1:5])

        if not 0 <= class_id < len(CLASS_NAMES):
            continue

        x1 = max(0, int((xc - bw / 2) * w))
        y1 = max(0, int((yc - bh / 2) * h))
        x2 = min(w - 1, int((xc + bw / 2) * w))
        y2 = min(h - 1, int((yc + bh / 2) * h))

        cv2.rectangle(
            image, (x1, y1), (x2, y2), (0, 255, 0), 2
        )

        cv2.putText(
            image,
            f"GT: {CLASS_NAMES[class_id]}",
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )

    cv2.imwrite(str(GT_DIR / image_path.name), image)


# ==========================================================
# SAHI SLICED INFERENCE
# ==========================================================

def save_sahi_predictions(model, image_path, output_dir):
    result = get_sliced_prediction(
        image=str(image_path),
        detection_model=model,
        slice_height=SLICE_SIZE,
        slice_width=SLICE_SIZE,
        overlap_height_ratio=OVERLAP,
        overlap_width_ratio=OVERLAP,
        postprocess_type="GREEDYNMM",
        postprocess_match_metric="IOS",
        postprocess_match_threshold=MATCH_THRESHOLD,
        verbose=0,
    )

    image = cv2.imread(str(image_path))

    if image is None:
        print("Cannot read:", image_path)
        return

    # Draw merged SAHI predictions on the original image.
    for obj in result.object_prediction_list:
        x1, y1, x2, y2 = map(int, obj.bbox.to_xyxy())

        class_name = obj.category.name
        confidence = float(obj.score.value)

        cv2.rectangle(
            image, (x1, y1), (x2, y2), (0, 165, 255), 2
        )

        label = f"{class_name}: {confidence:.2f}"

        cv2.putText(
            image,
            label,
            (max(0, x1), max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 165, 255),
            2,
        )

    cv2.imwrite(str(output_dir / image_path.name), image)

    print(
        f"  {output_dir.name}: "
        f"{len(result.object_prediction_list)} detections"
    )


# ==========================================================
# RUN EVALUATION ON THE SAME TEST IMAGES
# ==========================================================

def main():
    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f"Image folder missing: {IMAGE_DIR}")

    image_paths = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".bmp", ".webp"
        }
    )

    if not image_paths:
        raise RuntimeError(f"No test images found in {IMAGE_DIR}")

    print(f"\nTotal test images: {len(image_paths)}")

    for i, image_path in enumerate(image_paths, start=1):
        print(f"\n[{i}/{len(image_paths)}] {image_path.name}")

        save_ground_truth(image_path)

        save_sahi_predictions(
            model1, image_path, MODEL_1_DIR
        )

        save_sahi_predictions(
            model2, image_path, MODEL_2_DIR
        )

    print("\nEvaluation image generation completed.")
    print("Ground truth: ", GT_DIR.resolve())
    print("INT8 model 1: ", MODEL_1_DIR.resolve())
    print("INT8 model 2: ", MODEL_2_DIR.resolve())


if __name__ == "__main__":
    main()

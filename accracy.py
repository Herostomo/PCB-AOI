from ultralytics import YOLO
import os
import json


# ============================================================
# CONFIGURATION
# ============================================================

# Current working directory:
# C:/Users/kshit/PCB_AOI/PCB-AOI

MODEL_FP32 = r"PCB\best (1).pt"
MODEL_INT8 = r"PCB\best (1)_int8.onnx"

DATA_YAML = r"content\pcb-2\data.yaml"

# Evaluation settings
IMAGE_SIZE = 640
BATCH_SIZE = 1
DEVICE = "cpu"

# Folder for saving results
OUTPUT_DIR = "model_comparison"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# CHECK FILES
# ============================================================

print("=" * 70)
print("CHECKING FILES")
print("=" * 70)

files_to_check = [
    MODEL_FP32,
    MODEL_INT8,
    DATA_YAML,
    "test/images",
    "test/labels"
]

for path in files_to_check:

    if os.path.exists(path):
        print(f"[OK]      {path}")
    else:
        print(f"[MISSING] {path}")

print()


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate_model(model_path, model_name):

    print("\n")
    print("=" * 70)
    print(f"           EVALUATING {model_name}")
    print("=" * 70)

    # Load model
    model = YOLO(model_path)

    # --------------------------------------------------------
    # Run evaluation on TEST dataset
    # --------------------------------------------------------

    results = model.val(
        data=DATA_YAML,
        split="test",
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        plots=True,
        verbose=True
    )

    # --------------------------------------------------------
    # Extract detection metrics
    # --------------------------------------------------------

    precision = float(results.box.mp)

    recall = float(results.box.mr)

    map50 = float(results.box.map50)

    map5095 = float(results.box.map)

    # --------------------------------------------------------
    # Calculate F1
    # --------------------------------------------------------

    if precision + recall > 0:

        f1 = (
            2 * precision * recall
            / (precision + recall)
        )

    else:

        f1 = 0.0

    # --------------------------------------------------------
    # Model file size
    # --------------------------------------------------------

    model_size_mb = (
        os.path.getsize(model_path)
        / (1024 * 1024)
    )

    # --------------------------------------------------------
    # Store metrics
    # --------------------------------------------------------

    metrics = {

        "model": model_name,

        "model_path": model_path,

        "precision": precision,

        "recall": recall,

        "f1_score": f1,

        "mAP50": map50,

        "mAP50-95": map5095,

        "model_size_MB": model_size_mb,

        "image_size": IMAGE_SIZE,

        "batch_size": BATCH_SIZE,

        "device": DEVICE,

        "evaluation_split": "test"
    }

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print("\n")
    print("-" * 50)
    print(f"{model_name} RESULTS")
    print("-" * 50)

    print(f"Precision     : {precision:.6f}")
    print(f"Recall        : {recall:.6f}")
    print(f"F1 Score      : {f1:.6f}")
    print(f"mAP50         : {map50:.6f}")
    print(f"mAP50-95      : {map5095:.6f}")
    print(f"Model Size    : {model_size_mb:.2f} MB")

    print("-" * 50)

    # --------------------------------------------------------
    # Save individual JSON
    # --------------------------------------------------------

    output_file = os.path.join(
        OUTPUT_DIR,
        f"{model_name}_metrics.json"
    )

    with open(output_file, "w") as f:

        json.dump(
            metrics,
            f,
            indent=4
        )

    print(f"\nSaved metrics to:")
    print(output_file)

    return metrics


# ============================================================
# EVALUATE FP32 MODEL
# ============================================================

fp32_metrics = evaluate_model(
    MODEL_FP32,
    "FP32"
)


# ============================================================
# EVALUATE INT8 MODEL
# ============================================================

int8_metrics = evaluate_model(
    MODEL_INT8,
    "INT8"
)


# ============================================================
# COMBINE RESULTS
# ============================================================

comparison = {

    "FP32": fp32_metrics,

    "INT8": int8_metrics
}


comparison_file = os.path.join(
    OUTPUT_DIR,
    "FP32_vs_INT8_comparison.json"
)


with open(comparison_file, "w") as f:

    json.dump(
        comparison,
        f,
        indent=4
    )


# ============================================================
# CALCULATE DIFFERENCE
# ============================================================

def percentage_change(fp32_value, int8_value):

    if fp32_value == 0:

        return 0.0

    return (
        (int8_value - fp32_value)
        / fp32_value
    ) * 100


metrics_to_compare = [
    ("Precision", "precision"),
    ("Recall", "recall"),
    ("F1 Score", "f1_score"),
    ("mAP50", "mAP50"),
    ("mAP50-95", "mAP50-95"),
    ("Model Size (MB)", "model_size_MB")
]


# ============================================================
# PRINT FINAL COMPARISON
# ============================================================

print("\n\n")

print("=" * 80)
print("                     FINAL COMPARISON")
print("=" * 80)

print(
    f"{'Metric':<22}"
    f"{'FP32':>15}"
    f"{'INT8':>15}"
    f"{'Change (%)':>15}"
)

print("-" * 67)


for label, key in metrics_to_compare:

    fp32_value = fp32_metrics[key]

    int8_value = int8_metrics[key]

    change = percentage_change(
        fp32_value,
        int8_value
    )

    print(
        f"{label:<22}"
        f"{fp32_value:>15.4f}"
        f"{int8_value:>15.4f}"
        f"{change:>14.2f}%"
    )


print("=" * 80)


# ============================================================
# SAVE COMPARISON TABLE AS JSON
# ============================================================

comparison_with_change = {

    "FP32": fp32_metrics,

    "INT8": int8_metrics,

    "percentage_change": {

        label: percentage_change(
            fp32_metrics[key],
            int8_metrics[key]
        )

        for label, key in metrics_to_compare
    }
}


with open(
    os.path.join(
        OUTPUT_DIR,
        "complete_comparison.json"
    ),
    "w"
) as f:

    json.dump(
        comparison_with_change,
        f,
        indent=4
    )


# ============================================================
# DONE
# ============================================================

print("\n")
print("=" * 70)
print("EVALUATION COMPLETE")
print("=" * 70)

print("\nResults saved in:")

print(
    os.path.abspath(OUTPUT_DIR)
)

print("\nFiles created:")

print("  FP32_metrics.json")

print("  INT8_metrics.json")

print("  FP32_vs_INT8_comparison.json")

print("  complete_comparison.json")

print("\nUltralytics validation plots are also generated.")
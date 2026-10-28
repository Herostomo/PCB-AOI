
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ultralytics import YOLO


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODELS = {
    "FP32": BASE_DIR / "PTQ" / "best (1).pt",
    "PTQ_INT8": BASE_DIR / "PTQ" / "best (1)_int8.onnx",
    "QAT_INT8": BASE_DIR / "QAT" / "best_qat_fiq_packed.onnx",
}

DATA_YAML = BASE_DIR / "content" / "pcb-2" / "data.yaml"

OUTPUT_DIR = BASE_DIR / "confusion_matrix_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.001
NMS_IOU_THRESHOLD = 0.7


# ============================================================
# 2. HELPER: GET MODEL CLASS NAMES
# ============================================================

def get_class_names(model):
    names = model.names

    if isinstance(names, dict):
        return [names[i] for i in sorted(names.keys())]

    return list(names)


# ============================================================
# 3. EVALUATE ONE MODEL
# ============================================================

def generate_confusion_matrix(model_name, model_path):

    print("\n" + "=" * 70)
    print(f"MODEL: {model_name}")
    print(f"PATH:  {model_path}")
    print("=" * 70)

    if not model_path.is_file():
        print(f"SKIPPED: Model file not found: {model_path}")
        return False

    try:
        # Load trained model
        model = YOLO(str(model_path))

        print("Classes:", model.names)
        print("Running validation. Please wait...")

        # IMPORTANT:
        # plots=True enables the validation confusion-matrix
        # processing and plotting in Ultralytics.
        results = model.val(
            data=str(DATA_YAML),
            split="val",
            imgsz=IMAGE_SIZE,
            batch=1,
            device="cpu",
            conf=CONFIDENCE_THRESHOLD,
            iou=NMS_IOU_THRESHOLD,
            plots=True,
            verbose=True
        )

        # ----------------------------------------------------
        # 4. EXTRACT THE POPULATED CONFUSION MATRIX
        # ----------------------------------------------------

        confusion_object = getattr(
            results, "confusion_matrix", None
        )

        if confusion_object is None:
            raise RuntimeError(
                "Validation did not return a confusion matrix."
            )

        raw_matrix = np.asarray(
            confusion_object.matrix,
            dtype=np.float64
        )

        print("\nRaw confusion matrix:")
        print(raw_matrix)
        print("Raw matrix shape:", raw_matrix.shape)
        print("Total matrix entries:", raw_matrix.sum())

        # Never create a misleading all-zero percentage plot.
        if raw_matrix.size == 0 or raw_matrix.sum() == 0:
            raise RuntimeError(
                "The confusion matrix is empty. Validation may "
                "not have populated it. Check plots=True, the "
                "Ultralytics version, and the validation output."
            )

        # ----------------------------------------------------
        # 5. LABELS
        # ----------------------------------------------------

        class_names = get_class_names(model)
        labels = class_names + ["background"]

        expected_shape = (len(labels), len(labels))

        if raw_matrix.shape != expected_shape:
            raise RuntimeError(
                f"Matrix shape is {raw_matrix.shape}, but "
                f"{expected_shape} was expected. Check the "
                "number of model classes and background entry."
            )

        # Ultralytics detection confusion matrix convention:
        # rows    = predicted classes
        # columns = actual / ground-truth classes
        #
        # Do NOT transpose this matrix.

        counts = raw_matrix.copy()

        # ----------------------------------------------------
        # 6. NORMALIZE EACH ACTUAL-CLASS COLUMN
        # ----------------------------------------------------

        column_totals = counts.sum(axis=0, keepdims=True)

        percentages = np.divide(
            counts * 100.0,
            column_totals,
            out=np.zeros_like(counts),
            where=column_totals != 0
        )

        print("\nNormalized percentages:")
        print(np.round(percentages, 2))

        # ----------------------------------------------------
        # 7. ANNOTATE CELLS: PERCENTAGE + RAW COUNT
        # ----------------------------------------------------

        annotations = np.empty(counts.shape, dtype=object)

        for row in range(counts.shape[0]):
            for col in range(counts.shape[1]):

                count = int(round(counts[row, col]))
                percent = percentages[row, col]

                annotations[row, col] = (
                    f"{percent:.1f}%\n(n={count})"
                )

        # ----------------------------------------------------
        # 8. PLOT THE PERCENTAGE CONFUSION MATRIX
        # ----------------------------------------------------

        fig, ax = plt.subplots(figsize=(14, 11))

        sns.heatmap(
            percentages,
            annot=annotations,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=100,
            linewidths=0.5,
            linecolor="white",
            square=True,
            xticklabels=labels,
            yticklabels=labels,
            cbar_kws={
                "label": "Percentage of actual-class instances (%)",
                "ticks": np.arange(0, 101, 10)
            },
            annot_kws={"size": 9},
            ax=ax
        )

        ax.set_title(
            f"Normalized Confusion Matrix - {model_name}",
            fontsize=15,
            pad=20
        )

        ax.set_xlabel(
            "Actual / Ground-Truth Class",
            fontsize=12,
            labelpad=12
        )

        ax.set_ylabel(
            "Predicted Class",
            fontsize=12,
            labelpad=12
        )

        plt.xticks(rotation=40, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()

        image_path = (
            OUTPUT_DIR / f"confusion_matrix_{model_name}.png"
        )

        fig.savefig(
            image_path,
            dpi=400,
            bbox_inches="tight"
        )

        plt.show()
        plt.close(fig)

        # ----------------------------------------------------
        # 9. EXPORT PERCENTAGE CSV
        # ----------------------------------------------------

        percentage_df = pd.DataFrame(
            percentages,
            index=labels,
            columns=labels
        )

        percentage_df.to_csv(
            OUTPUT_DIR / f"{model_name}_percentages.csv",
            float_format="%.3f"
        )

        # ----------------------------------------------------
        # 10. EXPORT RAW COUNTS CSV
        # ----------------------------------------------------

        count_df = pd.DataFrame(
            counts.astype(int),
            index=labels,
            columns=labels
        )

        count_df.to_csv(
            OUTPUT_DIR / f"{model_name}_counts.csv"
        )

        # ----------------------------------------------------
        # 11. PRINT SUMMARY
        # ----------------------------------------------------

        print(f"\nSUCCESS: {model_name}")
        print(f"PNG: {image_path}")
        print(
            "Percentages CSV:",
            OUTPUT_DIR / f"{model_name}_percentages.csv"
        )
        print(
            "Counts CSV:",
            OUTPUT_DIR / f"{model_name}_counts.csv"
        )

        return True

    except Exception as error:
        print(f"\nFAILED: {model_name}")
        print(f"{type(error).__name__}: {error}")
        return False


# ============================================================
# 12. MAIN
# ============================================================

def main():

    print("=" * 70)
    print("PCB AOI - PERCENTAGE CONFUSION MATRIX GENERATOR")
    print("=" * 70)

    print(f"Project folder: {BASE_DIR}")
    print(f"Dataset YAML:   {DATA_YAML}")
    print(f"Output folder:  {OUTPUT_DIR}")

    if not DATA_YAML.is_file():
        raise FileNotFoundError(
            f"\nDataset YAML not found:\n{DATA_YAML}\n"
            "Check the path to content/pcb-2/data.yaml."
        )

    successful = []
    failed = []

    for model_name, model_path in MODELS.items():

        if generate_confusion_matrix(model_name, model_path):
            successful.append(model_name)
        else:
            failed.append(model_name)

    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)

    print("Successful:", successful)
    print("Failed:", failed)
    print("Results folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

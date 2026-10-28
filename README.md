<div align="center">

# 🔍 PCB-AOI
### Automated Optical Inspection of Printed Circuit Boards with YOLOv8m, INT8 Quantization (PTQ & QAT) and SAHI

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8m-00FFFF)](https://github.com/ultralytics/ultralytics)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-INT8-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![SAHI](https://img.shields.io/badge/SAHI-Sliced%20Inference-orange)](https://github.com/obss/sahi)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

<img src="sahi_output/pcb_result.png" width="45%" alt="FP32 + SAHI detection on a PCB"/>
<img src="sahi_output/int8_sahi_result.png" width="45%" alt="INT8 + SAHI detection on a PCB"/>

<sub><b>Left:</b> FP32 model + SAHI &nbsp;|&nbsp; <b>Right:</b> INT8 ONNX model + SAHI — detecting <code>short</code> defects on a bare PCB</sub>

</div>

---

## 📖 Table of Contents
- [Overview](#-overview)
- [Key Results](#-key-results)
- [Pipeline](#-pipeline)
- [Defect Classes](#-defect-classes)
- [Sample Images](#-sample-images)
- [Detailed Results & Plots](#-detailed-results--plots)
- [Repository Structure](#-repository-structure)
- [Installation](#-installation)
- [Dataset](#-dataset)
- [Usage](#-usage)
- [Training Configuration](#-training-configuration)
- [Notes & Known Limitations](#-notes--known-limitations)
- [License](#-license)

---

## 🧭 Overview

Printed circuit board defects are tiny (often just a few pixels wide) and must be caught reliably on the factory floor. This project builds a complete **deep-learning AOI system** that:

1. **Trains** a YOLOv8m detector on six PCB defect types.
2. **Compresses** it to **INT8** using two strategies — **Post-Training Quantization (PTQ)** and **Quantization-Aware Training (QAT)** with NVIDIA ModelOpt — halving the model size (~50 MB → ~25 MB) for CPU / edge deployment through ONNX Runtime.
3. **Detects tiny defects** on full-resolution boards with **SAHI** (Slicing Aided Hyper Inference).
4. **Compares** FP32 vs PTQ-INT8 vs QAT vs QAT-INT8 (ONNX) on precision, recall, F1, mAP and size, and validates generalisation with **5-fold cross-validation**.

**Highlights**

- ✅ ~**99% mAP@50** with the FP32 and QAT models on the validation split
- ✅ **QAT recovers nearly all the accuracy lost by PTQ** at the same ~25 MB INT8 size
- ✅ Graph-level inspection tools to **verify the exported ONNX is truly INT8** (Q/DQ nodes, weight dtypes)
- ✅ Reproducible Colab notebooks + local Windows-friendly scripts

---

## 🏆 Key Results

Evaluated on the validation split, 640×640, batch 1, CPU (`model_comparison/four_model_comparison.json`).

| Model | Precision | Recall | F1 | mAP@50 | mAP@50-95 | Size (MB) |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|
| **FP32** (baseline `.pt`) | 0.982 | 0.991 | 0.986 | **0.9905** | **0.6310** | 49.6 |
| **PTQ INT8** (ONNX) | 0.975 | 0.987 | 0.981 | 0.9822 | 0.5833 | **25.1** |
| **QAT** (`.pt`) | 0.980 | 0.991 | 0.985 | 0.9904 | 0.6249 | 49.9 |
| **QAT-FIQ INT8** (ONNX) | 0.979 | 0.986 | 0.982 | 0.9890 | 0.6229 | **25.1** |

**Takeaways**

- **PTQ** halves the model size but loses ≈ **4.8 points** of mAP@50-95 (0.631 → 0.583).
- **QAT-FIQ INT8** keeps the same ~25 MB size while losing only ≈ **0.8 points** of mAP@50-95 (0.631 → 0.623) and ≈ 0.15 points of mAP@50 — a much better accuracy/size trade-off.

### 5-Fold Cross-Validation (quick run)

A fast 5-fold CV (YOLOv8n, 5 epochs, 512 px — a smoke-test configuration) checks that performance isn't a lucky split (`cv_results.csv`, `cv_summary.csv`):

| Metric | Mean ± Std |
|:--|:--:|
| Precision | 94.56 % ± 1.01 |
| Recall | 89.99 % ± 0.70 |
| mAP@50 | 94.50 % ± 0.59 |
| mAP@50-95 | 46.14 % ± 0.47 |

> The low standard deviation across folds shows stable behaviour even with this deliberately short, small-model run. Increase `EPOCHS`/use `yolov8m.pt` in the notebook for a final comparison.

---

## 🔄 Pipeline

```mermaid
flowchart LR
    A[Roboflow PCB dataset<br/>6 defect classes] --> B[Train YOLOv8m<br/>100 epochs, AdamW]
    B --> C[FP32 best.pt]
    C --> D[PTQ<br/>ONNX INT8 calibration]
    C --> E[QAT fine-tuning<br/>NVIDIA ModelOpt]
    E --> F[QAT-FIQ INT8 ONNX]
    D --> G[Evaluation<br/>P / R / F1 / mAP / size]
    F --> G
    C --> G
    D --> H[SAHI sliced inference<br/>512px, 20% overlap]
    F --> H
    G --> I[Confusion matrices & JSON reports]
    H --> J[Annotated PCB images]
```

---

## 🧩 Defect Classes

| # | Class | Description |
|:-:|:--|:--|
| 0 | `missing_hole` | Drilled hole absent from the pad |
| 1 | `mouse_bite` | Small notches along the board / trace edge |
| 2 | `open_circuit` | Broken trace — circuit is interrupted |
| 3 | `short` | Unintended copper bridge between traces |
| 4 | `spur` | Thin copper protrusion from a trace |
| 5 | `spurious_copper` | Leftover copper where none should be |

---

## 🖼️ Sample Images

Input boards included in the repo for quick testing:

<div align="center">

| Short | Open circuit |
|:--:|:--:|
| <img src="04_short_14_jpg.rf.05430cdfea750328c3b1c306ba758212.jpg" width="320"/> | <img src="01_open_circuit_08_jpg.rf.c0a1a8a2b0eab341f9de8f770e1b010e.jpg" width="320"/> |

</div>

### Validation predictions (PTQ model)

<div align="center">
<img src="PTQ/val_batch0_pred.jpg" width="48%" alt="Validation predictions"/>
<img src="PTQ/val_batch0_labels.jpg" width="48%" alt="Validation ground truth"/>

<sub><b>Left:</b> model predictions &nbsp;|&nbsp; <b>Right:</b> ground-truth labels</sub>
</div>

---

## 📊 Detailed Results & Plots

### Confusion matrices

<div align="center">

| FP32 (counts, `confusion_matrix.py`) | PTQ INT8 (normalized) | QAT (normalized) |
|:--:|:--:|:--:|
| <img src="confusion_matrix_results/confusion_matrix_FP32.png" width="300"/> | <img src="PTQ/confusion_matrix_normalized.png" width="300"/> | <img src="QAT/confusion_matrix_normalized%20%281%29.png" width="300"/> |

</div>

### Precision–Recall & F1 curves

<div align="center">

| | PTQ | QAT |
|:--|:--:|:--:|
| **PR curve** | <img src="PTQ/BoxPR_curve.png" width="330"/> | <img src="QAT/BoxPR_curve%20%281%29.png" width="330"/> |
| **F1 curve** | <img src="PTQ/BoxF1_curve.png" width="330"/> | <img src="QAT/BoxF1_curve%20%281%29.png" width="330"/> |

</div>

### Training curves

<div align="center">

| PTQ run (baseline training) | QAT fine-tuning |
|:--:|:--:|
| <img src="PTQ/results.png" width="420"/> | <img src="QAT/results%20%281%29.png" width="420"/> |

</div>

### Dataset label statistics

<div align="center">
<img src="PTQ/labels.jpg" width="60%" alt="Label distribution"/>
</div>

### Training batch mosaics

<div align="center">
<img src="PTQ/train_batch0.jpg" width="32%"/>
<img src="PTQ/train_batch1.jpg" width="32%"/>
<img src="PTQ/train_batch2.jpg" width="32%"/>
</div>

---

## 📁 Repository Structure

```
PCB-AOI/
├── model_training.ipynb                  # Colab: train YOLOv8m on the Roboflow PCB dataset
├── PCB_AOI_YOLOv8_5Fold_CV_QUICK (1).ipynb  # Colab: quick 5-fold cross-validation
├── metrics.ipynb                         # Colab: QAT (ModelOpt) → INT8 ONNX export + graph analysis
│
├── onnyx.py                              # PTQ: export FP32 .pt → INT8 ONNX (calibration on val set)
├── QAT.py                                # Quantization-aware fine-tuning of the trained model
├── FIQ.py                                # QAT checkpoint → INT8 ONNX (Q/DQ packed) export
├── inspect_onnxruntime_graph.py          # ORT graph optimisation + QLinearConv/Q/DQ op counts
├── insect.py                             # Detailed ONNX quantization inspection → .txt report
├── hello.py                              # ONNX Runtime install sanity check
│
├── accracy.py                            # FP32 vs INT8 accuracy evaluation → JSON
├── confusion_matrix.py                   # Confusion matrices for FP32 / PTQ / QAT models
├── gd.py                                 # SAHI inference on the test set, both INT8 models vs ground truth
├── FP32Detect.py                         # SAHI inference with the FP32 model on a single image
├── INT8Detect.py                         # SAHI inference with the INT8 ONNX model on a single image
│
├── PTQ/                                  # FP32 weights, PTQ INT8 ONNX, plots from the baseline run
├── QAT/                                  # QAT weights, QAT INT8 ONNX models and plots
├── model_comparison/                     # JSON metric comparison of the four models
├── confusion_matrix_results/             # Confusion-matrix PNG + counts/percentages CSV
├── sahi_output/                          # Example SAHI-annotated output images
├── cv_results.csv / cv_summary.csv       # 5-fold CV per-fold + aggregated metrics
├── qat_quantization_inspection.txt       # Operator/dtype report of the QAT ONNX graph
├── LICENSE
└── .gitignore
```

---

## ⚙️ Installation

```bash
# 1. Clone
git clone https://github.com/<your-username>/PCB-AOI.git
cd PCB-AOI

# 2. (Recommended) virtual environment
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate

# 3. Core dependencies
pip install ultralytics sahi onnx onnxruntime onnxslim opencv-python \
            numpy pandas matplotlib seaborn pyyaml scikit-learn roboflow

# 4. Only needed for QAT (NVIDIA GPU + CUDA required)
pip install nvidia-modelopt
```

> **Tip:** Run `python hello.py` to confirm ONNX Runtime is installed correctly.

---

## 🗂️ Dataset

The dataset is **not stored in this repo** (`content/` is git-ignored). It is a Roboflow PCB defect dataset:

- Workspace: `tcc-r4j2r` · Project: `pcb-la0tj` · Version: `2` · Format: **YOLOv8**

Download it with the notebooks (they prompt for your Roboflow API key — never hard-code it), or manually, and place it so the scripts can find:

```
content/pcb-2/
├── data.yaml
├── train/{images,labels}
├── valid/{images,labels}
└── test/{images,labels}
```

---

## 🚀 Usage

### 1️⃣ Train the FP32 baseline
Open `model_training.ipynb` in Google Colab (GPU runtime) and run all cells. Copy the resulting `best.pt` to `PTQ/best (1).pt`.

### 2️⃣ Post-Training Quantization (PTQ → INT8 ONNX)
```bash
python onnyx.py
```
Exports the FP32 model to ONNX and quantizes it to INT8 using the dataset for calibration.

### 3️⃣ Quantization-Aware Training (QAT)
```bash
python QAT.py          # fine-tune with fake-quant nodes (needs CUDA GPU)
python FIQ.py          # export the QAT checkpoint to INT8 ONNX
```
(`metrics.ipynb` contains the full Colab version with ModelOpt setup and analysis.)

### 4️⃣ Verify the INT8 graph
```bash
python inspect_onnxruntime_graph.py   # ORT-optimised graph + op counts
python insect.py                      # writes qat_quantization_inspection.txt
```

### 5️⃣ Evaluate & compare models
```bash
python accracy.py            # precision / recall / F1 / mAP / size  → model_comparison/*.json
python confusion_matrix.py   # confusion matrices for FP32, PTQ INT8, QAT INT8
```

### 6️⃣ Detect defects on a PCB image with SAHI
```bash
python FP32Detect.py    # FP32 model  → sahi_output/pcb_result.png
python INT8Detect.py    # INT8 model  → sahi_output/
python gd.py            # run both INT8 models on the whole test set vs ground truth
```

**Default SAHI settings:** slice `512×512`, overlap `20 %`, confidence `0.35–0.40`, `GREEDYNMM` post-processing with `IOS` ≥ 0.5, plus a standard full-image pass.

### Minimal Python example
```python
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path="QAT/best_qat_fiq_packed.onnx",
    confidence_threshold=0.35,
    device="cpu",
)

result = get_sliced_prediction(
    "04_short_14_jpg.rf.05430cdfea750328c3b1c306ba758212.jpg",
    model,
    slice_height=512, slice_width=512,
    overlap_height_ratio=0.2, overlap_width_ratio=0.2,
)
result.export_visuals(export_dir="sahi_output", file_name="demo")
```

---

## 🛠️ Training Configuration

| Stage | Setting |
|:--|:--|
| **Baseline model** | YOLOv8m (`yolov8m.pt` pretrained) |
| Epochs / image size / batch | 100 / 608 / 8 |
| Optimizer | AdamW, `lr0=0.001`, `lrf=0.01`, weight decay `5e-4` |
| Augmentation | mosaic 1.0, fliplr 0.5, translate 0.05, scale 0.5 (no rotation / shear / mixup) |
| Early stopping | patience 20 · seed 42 · deterministic |
| **QAT fine-tuning** | 8-bit (`quantize=8`), 10 epochs, 640 px, batch 8, AdamW `lr0=1e-5`, patience 5 |
| **5-fold CV (quick)** | YOLOv8n, 5 epochs, 512 px, batch 16, patience 3, K = 5, seed 42 |

---

## ⚠️ Notes & Known Limitations

- **Hard-coded Windows paths:** several scripts (e.g. `QAT.py`, `FIQ.py`, `accracy.py`) use paths such as `PCB\best (1).pt`, `content\pcb-2\data.yaml` or `C:\Users\...`. Edit the config block at the top of each script to match your machine.
- **Some weights are referenced under `PCB\`** in scripts but live in `PTQ/` and `QAT/` in this repo — adjust `MODEL_PATH` accordingly.
- **QAT requires an NVIDIA GPU** with CUDA and `nvidia-modelopt`.
- The 5-fold CV is a quick smoke-test configuration, so its absolute numbers are lower than the full YOLOv8m results above.
- Metrics in the comparison table come from the **validation split**; for a final report also evaluate on the held-out `test` split.
- Large model files (`.pt`, `.onnx`, ~25–52 MB each) are included; consider [Git LFS](https://git-lfs.com/) if the repo grows.

---

## 📄 License

Distributed under the **MIT License** — see [`LICENSE`](LICENSE) for details.

© 2026 Kshitij Vijay Hedau

---

<div align="center">

⭐ If you found this project useful, please consider giving it a star!

</div>


from pathlib import Path
from collections import Counter
import onnx
import onnxruntime as ort

# ================= CONFIGURATION =================
MODEL_PATH = Path(r"QAT\best_qat_fiq_packed.onnx")
OUTPUT_PATH = Path(r"QAT\best_int8_ort_optimized.onnx")
# =================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH.resolve()}\n"
        "Update MODEL_PATH to your ONNX model location."
    )

print("ONNX Runtime version:", ort.__version__)
print("Input model:", MODEL_PATH.resolve())

# Configure ONNX Runtime graph optimization
options = ort.SessionOptions()
options.graph_optimization_level = (
    ort.GraphOptimizationLevel.ORT_ENABLE_ALL
)
options.optimized_model_filepath = str(
    OUTPUT_PATH.resolve()
)

# Creating the session runs graph optimization and saves
# the optimized graph to OUTPUT_PATH.
session = ort.InferenceSession(
    str(MODEL_PATH),
    sess_options=options,
    providers=["CPUExecutionProvider"],
)

print("\nOptimization completed.")
print("Optimized graph:", OUTPUT_PATH.resolve())
print("File exists:", OUTPUT_PATH.exists())

# Load the optimized graph and inspect its operators
model = onnx.load(str(OUTPUT_PATH))
operator_counts = Counter(
    node.op_type for node in model.graph.node
)

print("\n========== GRAPH SUMMARY ==========")
print("Total nodes:", len(model.graph.node))
print("QLinearConv nodes:",
      operator_counts.get("QLinearConv", 0))
print("QLinearMatMul nodes:",
      operator_counts.get("QLinearMatMul", 0))
print("Conv nodes:",
      operator_counts.get("Conv", 0))
print("QuantizeLinear nodes:",
      operator_counts.get("QuantizeLinear", 0))
print("DequantizeLinear nodes:",
      operator_counts.get("DequantizeLinear", 0))

print("\n========== ALL OPERATORS ==========")
for op, count in operator_counts.most_common():
    print(f"{op}: {count}")

print("\nDone. Original ONNX model was not modified.")

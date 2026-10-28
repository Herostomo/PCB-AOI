from pathlib import Path
from collections import Counter, defaultdict
import onnx
from onnx import TensorProto

# Change this to the QAT model or its ONNX Runtime optimized graph.
MODEL_PATH = Path(r"QAT\best_int8_ort_optimized.onnx")
REPORT_PATH = Path("qat_quantization_inspection.txt")

DTYPE_NAMES = {
    value: name for name, value in TensorProto.DataType.items()
}

def dtype_name(dtype):
    return DTYPE_NAMES.get(dtype, f"UNKNOWN({dtype})")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH.resolve()}\n"
        "Edit MODEL_PATH at the top of this script."
    )

model = onnx.load(str(MODEL_PATH))
try:
    model = onnx.shape_inference.infer_shapes(model)
except Exception as exc:
    print(f"Note: shape inference did not fully complete: {exc}")

graph = model.graph

# Build a tensor-name -> ONNX data-type map from initializers,
# graph inputs/outputs, and inferred intermediate value_info.
tensor_types = {}
initializer_names = set()

for init in graph.initializer:
    tensor_types[init.name] = init.data_type
    initializer_names.add(init.name)

for value in list(graph.input) + list(graph.value_info) + list(graph.output):
    if value.type.HasField("tensor_type"):
        elem_type = value.type.tensor_type.elem_type
        if elem_type:
            tensor_types[value.name] = elem_type

producer = {}
consumers = defaultdict(list)
for node in graph.node:
    for out_name in node.output:
        if out_name:
            producer[out_name] = node
    for in_name in node.input:
        if in_name:
            consumers[in_name].append(node)

lines = []
def log(s=""):
    print(s)
    lines.append(s)

counts = Counter(n.op_type for n in graph.node)
log(f"Model: {MODEL_PATH.resolve()}")
log(f"Graph nodes: {len(graph.node)}")
log("\nOperator counts:")
for op, count in counts.most_common():
    log(f"  {op}: {count}")

log("\nInitializer data types:")
init_counts = Counter(dtype_name(t.data_type) for t in graph.initializer)
for dtype, count in init_counts.most_common():
    log(f"  {dtype}: {count}")

log("\nConv node input/weight/output types:")
conv_nodes = [n for n in graph.node if n.op_type == "Conv"]
for i, node in enumerate(conv_nodes, 1):
    x = node.input[0] if len(node.input) > 0 else ""
    w = node.input[1] if len(node.input) > 1 else ""
    y = node.output[0] if node.output else ""
    x_type = tensor_types.get(x)
    w_type = tensor_types.get(w)
    y_type = tensor_types.get(y)

    x_prod = producer.get(x)
    y_consumers = consumers.get(y, [])
    x_producer_desc = (
        f"{x_prod.op_type} ({x_prod.name or 'unnamed'})"
        if x_prod else "graph input / unknown"
    )
    y_consumer_desc = ",".join(n.op_type for n in y_consumers) or "none/graph output"

    log(
        f"  Conv #{i}: {node.name or '(unnamed)'}\n"
        f"    input X: {x!r} dtype={dtype_name(x_type) if x_type else 'UNKNOWN'} "
        f"(producer: {x_producer_desc})\n"
        f"    weight W: {w!r} dtype={dtype_name(w_type) if w_type else 'UNKNOWN'} "
        f"(initializer: {w in initializer_names})\n"
        f"    output Y: {y!r} dtype={dtype_name(y_type) if y_type else 'UNKNOWN'} "
        f"(consumers: {y_consumer_desc})"
    )

log("\nQuantizeLinear / DequantizeLinear paths:")
qdq_nodes = [n for n in graph.node if n.op_type in ("QuantizeLinear", "DequantizeLinear")]
for i, node in enumerate(qdq_nodes, 1):
    inp = node.input[0] if node.input else ""
    out = node.output[0] if node.output else ""
    inp_type = tensor_types.get(inp)
    out_type = tensor_types.get(out)
    log(
        f"  {node.op_type} #{i}: {inp!r} "
        f"({dtype_name(inp_type) if inp_type else 'UNKNOWN'}) -> "
        f"{out!r} ({dtype_name(out_type) if out_type else 'UNKNOWN'})"
    )

log("\nSummary:")
log(f"  Conv nodes: {counts.get('Conv', 0)}")
log(f"  QLinearConv nodes: {counts.get('QLinearConv', 0)}")
log(f"  QuantizeLinear nodes: {counts.get('QuantizeLinear', 0)}")
log(f"  DequantizeLinear nodes: {counts.get('DequantizeLinear', 0)}")
log("\nInterpretation guidance:")
log("  - Conv input and weight both FLOAT/FLOAT16 usually indicate floating-point Conv.")
log("  - INT8/UINT8 input and weights on Conv are evidence of integer Conv, if valid for that operator.")
log("  - DequantizeLinear immediately before Conv often means Conv receives floating-point data.")
log("  - Q/DQ node counts alone do not prove full-integer inference.")
log("  - Unknown intermediate types mean this graph alone did not expose enough type information.")
log("  - Check actual execution-provider support and runtime profiling before claiming hardware INT8 execution.")

REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
print(f"\nReport saved to: {REPORT_PATH.resolve()}")